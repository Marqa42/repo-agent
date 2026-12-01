import asyncio
import json
from collections.abc import Callable

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import SecretStr

from app.llm import openai_provider
from app.llm.errors import LLMError, LLMErrorKind
from app.llm.models import LLMRequest, LLMResponse

KEY = "synthetic-secret"
SELECTION = {
    "description_evidence": [1],
    "architecture_evidence": [],
    "possible_features": [],
}


def install_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    def client(**kwargs: object) -> AsyncOpenAI:
        assert kwargs["max_retries"] == 0
        assert kwargs["base_url"] == "https://api.openai.com/v1"
        return AsyncOpenAI(**kwargs)

    def transport(*, follow_redirects: bool) -> httpx.AsyncClient:
        assert not follow_redirects
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(openai_provider, "DefaultAsyncHttpxClient", transport)
    monkeypatch.setattr(openai_provider, "AsyncOpenAI", client)


def run_provider(retries: int = 2) -> LLMResponse:
    provider = openai_provider.OpenAIProvider(
        SecretStr(KEY), "test-model", 5, 600, retries
    )
    return asyncio.run(provider.analyze(LLMRequest(context_json='{"evidence":[]}')))


def output_response(
    content: dict[str, object], status: str = "completed"
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_test",
            "object": "response",
            "status": status,
            "output": [
                {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [content],
                }
            ],
        },
    )


def test_openai_structured_output_after_transient_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503, json={"error": {"message": "try again"}})
        return output_response(
            {"type": "output_text", "text": json.dumps(SELECTION), "annotations": []}
        )

    install_transport(monkeypatch, handler)

    assert run_provider(retries=1) == LLMResponse(**SELECTION)
    assert len(calls) == 2
    assert calls[1].url.path == "/v1/responses"
    body = json.loads(calls[1].content)
    assert body["model"] == "test-model"
    assert body["max_output_tokens"] == 600
    assert body["store"] is False
    assert body["text"]["format"]["type"] == "json_schema"
    assert body["text"]["format"]["strict"] is True
    assert "untrusted data" in body["instructions"]


@pytest.mark.parametrize(
    ("status", "code", "kind", "expected_calls"),
    [
        (401, "invalid_api_key", LLMErrorKind.AUTHORIZATION, 1),
        (403, "permission_denied", LLMErrorKind.AUTHORIZATION, 1),
        (429, "insufficient_quota", LLMErrorKind.RATE_LIMIT, 1),
        (429, "rate_limit_exceeded", LLMErrorKind.RATE_LIMIT, 2),
        (504, "gateway_timeout", LLMErrorKind.TIMEOUT, 2),
        (400, "bad_request", LLMErrorKind.UNAVAILABLE, 1),
    ],
)
def test_openai_error_classification_and_retry_limit(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    code: str,
    kind: LLMErrorKind,
    expected_calls: int,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"error": {"message": KEY, "code": code}})

    install_transport(monkeypatch, handler)
    with pytest.raises(LLMError) as exc:
        run_provider(retries=1)
    assert calls == expected_calls
    assert exc.value.kind is kind
    assert KEY not in str(exc.value)


def test_openai_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    install_transport(monkeypatch, handler)
    with pytest.raises(LLMError) as exc:
        run_provider(retries=0)
    assert exc.value.kind is LLMErrorKind.TIMEOUT


@pytest.mark.parametrize(
    ("content", "status"),
    [
        ({"type": "refusal", "refusal": "declined"}, "completed"),
        ({"type": "output_text", "text": "{}", "annotations": []}, "completed"),
        (
            {
                "type": "output_text",
                "text": json.dumps({**SELECTION, "purpose": "invented purpose"}),
                "annotations": [],
            },
            "completed",
        ),
        (
            {"type": "output_text", "text": json.dumps(SELECTION), "annotations": []},
            "incomplete",
        ),
    ],
)
def test_openai_rejects_invalid_output(
    monkeypatch: pytest.MonkeyPatch, content: dict[str, object], status: str
) -> None:
    install_transport(monkeypatch, lambda request: output_response(content, status))
    with pytest.raises(LLMError) as exc:
        run_provider()
    assert exc.value.kind is LLMErrorKind.INVALID_RESPONSE


def test_openai_agent_round_trip_with_multiple_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.agent.schemas import AgentRequest
    from app.schemas.analysis import ProjectAnalysis

    final = ProjectAnalysis(
        project_name="test",
        description=None,
        purpose=None,
        languages=[],
        detected_technologies=[],
        possible_features=[],
        architecture_summary=None,
        evidence=[],
        limitations=["No files read."],
    )
    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        payloads.append(body)
        assert body["parallel_tool_calls"] is True
        assert body["store"] is False
        assert body["text"]["format"]["name"] == "ProjectAnalysis"
        if len(payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "resp_tools",
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "id": f"fc_{index}",
                            "call_id": f"call_{index}",
                            "name": "get_file_tree",
                            "arguments": "{}",
                        }
                        for index in range(2)
                    ],
                },
            )
        assert [item["call_id"] for item in body["input"][1:]] == [
            "call_0",
            "call_1",
            "call_0",
            "call_1",
        ]
        return output_response(
            {"type": "output_text", "text": final.model_dump_json(), "annotations": []}
        )

    install_transport(monkeypatch, handler)

    async def run() -> None:
        provider = openai_provider.OpenAIProvider(SecretStr(KEY), "test", 5, 600, 0)
        inputs = [{"role": "user", "content": "test"}]
        tools = [
            {
                "type": "function",
                "name": "get_file_tree",
                "description": "List files",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            }
        ]
        turn = await provider.agent_turn(
            AgentRequest("instructions", inputs, tools, lambda: None)
        )
        assert [call.call_id for call in turn.calls] == ["call_0", "call_1"]
        inputs += [
            {"type": "function_call", **call.model_dump()} for call in turn.calls
        ]
        inputs += [
            {"type": "function_call_output", "call_id": call.call_id, "output": "{}"}
            for call in turn.calls
        ]
        turn = await provider.agent_turn(
            AgentRequest("instructions", inputs, tools, lambda: None)
        )
        assert turn.analysis == final

    asyncio.run(run())


def test_agent_retry_budget_is_checked_before_resending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.agent.orchestrator import AgentLimitExceeded
    from app.agent.schemas import AgentRequest

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": {"message": "try again"}})

    def refuse_retry() -> None:
        raise AgentLimitExceeded("Agent context byte limit reached")

    install_transport(monkeypatch, handler)
    provider = openai_provider.OpenAIProvider(SecretStr(KEY), "test", 5, 600, 2)
    with pytest.raises(AgentLimitExceeded):
        asyncio.run(
            provider.agent_turn(AgentRequest("instructions", [], [], refuse_retry))
        )
    assert calls == 1


def test_openai_malformed_response_envelope_is_controlled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_transport(
        monkeypatch,
        lambda request: httpx.Response(
            200, json={"id": "broken", "status": "completed", "output": None}
        ),
    )
    with pytest.raises(LLMError) as exc:
        run_provider()
    assert exc.value.kind is LLMErrorKind.INVALID_RESPONSE
