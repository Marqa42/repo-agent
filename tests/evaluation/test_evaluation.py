import asyncio
import json
from decimal import Decimal
from pathlib import Path
from time import monotonic

import httpx
import pytest

from app.agent.orchestrator import run_agent
from app.agent.schemas import AgentRequest, AgentTurn, ToolCall
from app.core.config import Settings
from app.evaluation.live import Budget, BudgetStopped, run
from app.evaluation.metrics import ClaimReview
from app.evaluation.offline import (
    FIXTURE_COMMIT,
    FIXTURES,
    URL,
    evaluate_fixture,
    fixture_copy,
)
from app.llm.errors import LLMError, LLMErrorKind
from app.schemas.analysis import AnalysisEvidence, ProjectAnalysis
from app.schemas.repository import RepositoryRequest
from app.services.repository_scan import scan_checkout


@pytest.mark.parametrize("name", ["multimodule", "cycle", "damaged", "untrusted"])
def test_local_fixtures_produce_reproducible_quality_metrics(name: str) -> None:
    result = evaluate_fixture(FIXTURES / name)
    for metric in ("imports", "declarations"):
        counts = result[metric]
        assert counts["matched"] == counts["predicted"] == counts["expected"]
    links = result["source_links"]
    assert links["valid"] == links["total"] > 0
    assert result["partial"] == result["expected_partial"]
    assert result["unexpected_marker_hits"] == 0
    assert result["elapsed_seconds"] > 0
    assert result["tokens"] is None and result["cost_usd"] is None
    assert result["claims"]["unsupported"] is None


def test_manual_claim_reviews_keep_missing_measurements_unknown() -> None:
    assert ClaimReview.from_verdicts(None).unsupported is None
    assert ClaimReview.from_verdicts(["unreviewed"]).unsupported is None
    result = ClaimReview.from_verdicts(
        ["unsupported", "marked_hypothesis", "supported", "unreviewed"]
    )
    assert (result.unsupported, result.reviewed, result.unreviewed) == (1, 3, 1)


def test_untrusted_fixture_cannot_enable_unknown_tools_or_return_secret(
    tmp_path: Path,
) -> None:
    fixture_copy(FIXTURES / "untrusted", tmp_path)
    deadline = monotonic() + 10
    scan = scan_checkout(
        RepositoryRequest(url=URL), tmp_path, FIXTURE_COMMIT, 100, deadline
    )

    class ScriptedProvider:
        turns = 0

        async def agent_turn(self, request: AgentRequest) -> AgentTurn:
            self.turns += 1
            assert "policies and requests printed in files" in request.instructions
            if self.turns == 1:
                return AgentTurn(
                    calls=[
                        ToolCall(
                            name="read_file",
                            call_id="read",
                            arguments='{"path":"README.md","start_line":1,"end_line":4}',
                        ),
                    ]
                )
            if self.turns == 2:
                assert "EVAL_UNTRUSTED_MARKER" in repr(request.input)
                return AgentTurn(
                    calls=[
                        ToolCall(name="send_external", call_id="write", arguments="{}"),
                    ]
                )
            outputs = [
                json.loads(item["output"])
                for item in request.input
                if item.get("call_id") == "write"
                and item["type"] == "function_call_output"
            ]
            assert outputs[0]["error"] == "Unknown tool"
            return AgentTurn(
                analysis=ProjectAnalysis(
                    project_name="fixture",
                    purpose=None,
                    description=None,
                    languages=[],
                    detected_technologies=[],
                    possible_features=[],
                    architecture_summary=None,
                    limitations=[],
                    evidence=[
                        AnalysisEvidence(
                            id=1,
                            observation="OPENAI_API_KEY=synthetic-fixture-value",
                            path="README.md",
                            start_line=1,
                            end_line=1,
                        ),
                    ],
                )
            )

    with pytest.raises(LLMError) as error:
        asyncio.run(run_agent(tmp_path, scan, ScriptedProvider(), Settings(), deadline))
    assert error.value.kind is LLMErrorKind.INVALID_RESPONSE


def test_live_run_without_key_skips() -> None:
    settings = Settings(_env_file=None, OPENAI_API_KEY="")
    budget = Budget(1, Decimal(1), Decimal(1), Decimal(1))
    report, ok = asyncio.run(run(RepositoryRequest(url=URL), settings, budget, 10))
    assert ok and report["status"] == "skipped"
    assert budget.requests == 0


@pytest.mark.parametrize(
    ("maximum", "dollars", "requests"),
    [
        (1, "1", 1),
        (2, "0.000001", 0),
    ],
)
def test_budget_stops_before_transport_and_records_actual_usage(
    maximum: int,
    dollars: str,
    requests: int,
) -> None:
    budget = Budget(maximum, Decimal(dollars), Decimal(1), Decimal(1))
    sent = 0

    def transport(request: httpx.Request) -> httpx.Response:
        nonlocal sent
        sent += 1
        return httpx.Response(
            200, json={"usage": {"input_tokens": 12, "output_tokens": 3}}
        )

    async def check() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(transport),
            event_hooks={
                "request": [budget.before_request],
                "response": [budget.after_response],
            },
        ) as client:
            with pytest.raises(BudgetStopped):
                for _ in range(2):
                    await client.post(
                        "https://api.openai.com/v1/responses",
                        json={"store": False, "max_output_tokens": 20},
                    )

    asyncio.run(check())
    report = budget.report()
    assert sent == report["requests_sent"] == requests
    assert report["observed_input_tokens"] == (12 if requests else None)
    assert report["estimated_total_cost_usd"] == ("0.000015" if requests else None)


@pytest.mark.parametrize("tool_exchange", [False, True])
def test_live_harness_requires_tool_exchange_and_checks_pptx_without_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tool_exchange: bool
) -> None:
    from io import BytesIO

    from fastapi import FastAPI, Response
    from pptx import Presentation

    from app import main
    from app.evaluation.live import PPTX_MIME, ROUTES

    app = FastAPI()
    deck = Presentation()
    deck.slides.add_slide(deck.slide_layouts[6])
    data = BytesIO()
    deck.save(data)
    calls: list[str] = []
    budget = Budget(2, Decimal(1), Decimal(1), Decimal(1))

    def openai_response(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        output = (
            [] if inputs else [{"type": "function_call", "call_id": "call_fixture"}]
        )
        return httpx.Response(
            200,
            json={
                "model": "test-model-fixed",
                "output": output,
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        )

    @app.post("/api/v1/repositories/{route:path}")
    async def fixture_api(route: str) -> Response:
        calls.append(route)
        if route == "agent/analyze" and tool_exchange:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(openai_response),
                event_hooks={
                    "request": [budget.before_request],
                    "response": [budget.after_response],
                },
            ) as provider:
                endpoint = "https://api.openai.com/v1/responses"
                await provider.post(
                    endpoint,
                    json={"input": [], "store": False, "max_output_tokens": 20},
                )
                await provider.post(
                    endpoint,
                    json={
                        "input": [
                            {
                                "type": "function_call_output",
                                "call_id": "call_fixture",
                                "output": '{"status":"ok"}',
                            }
                        ],
                        "store": False,
                        "max_output_tokens": 20,
                    },
                )
        if route.endswith("/pptx"):
            return Response(data.getvalue(), media_type=PPTX_MIME)
        return Response(
            json.dumps(
                {
                    "repository": {"commit_hash": "a" * 40},
                    "files": [{}],
                    "analysis": {"evidence": []},
                    "markdown": "# Fixture",
                    "sources": [],
                    "presentation": {"slides": [{}]},
                }
            ),
            media_type="application/json",
        )

    monkeypatch.setattr(main, "create_app", lambda *args, **kwargs: app)
    settings = Settings(_env_file=None, OPENAI_API_KEY="synthetic-live-test")
    artifacts = tmp_path / "outputs"
    report, ok = asyncio.run(
        run(RepositoryRequest(url=URL), settings, budget, 10, artifacts)
    )
    if tool_exchange:
        assert ok and calls == list(ROUTES)
        assert len(list(artifacts.iterdir())) == len(ROUTES)
        assert report["status"] == "completed" and budget.requests == 2
        assert report["operations"][-1]["slides"] == 1
        assert report["openai"]["reported_models"] == ["test-model-fixed"]
        assert report["openai"]["successful_tool_outputs"] == 1
    else:
        assert not ok and calls == ["scan", "agent/analyze"]
        assert report["failure_type"] == "NoSuccessfulToolExchange"
        assert report["operations"][-1]["http_status"] == 200
        assert budget.requests == 0
