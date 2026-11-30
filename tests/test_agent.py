import asyncio
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Event

import pytest
from httpx import ASGITransport, AsyncClient

from app.agent.orchestrator import AgentLimitExceeded, analyze_with_agent
from app.agent.schemas import AgentRequest, AgentTurn, ToolCall
from app.api import repositories
from app.core.config import Settings
from app.core.scan_limits import ScanTimedOut
from app.llm.errors import LLMError, LLMErrorKind
from app.main import create_app
from app.schemas.analysis import AnalysisEvidence, AnalysisHypothesis, ProjectAnalysis
from app.schemas.repository import RepositoryRequest
from app.services import repository_checkout
from app.tools.git_repository import RepositoryUnavailable, check_clone_time

REQUEST = RepositoryRequest(url="https://github.com/example/project")


def call(name: str, call_id: str, **args: object) -> ToolCall:
    return ToolCall(name=name, call_id=call_id, arguments=json.dumps(args))


def read(path: str = "src/main.py", call_id: str = "read") -> ToolCall:
    return call("read_file", call_id, path=path, start_line=1, end_line=2)


def analysis(path: str = "src/main.py", end_line: int = 2) -> ProjectAnalysis:
    return ProjectAnalysis(
        project_name="ignored-model-name",
        description="The source defines a greeting.",
        purpose=None,
        languages=[],
        detected_technologies=[],
        possible_features=[
            AnalysisHypothesis(
                hypothesis="Could serve as an example.", evidence_ids=[1]
            )
        ],
        architecture_summary="The entry point is a Python module.",
        evidence=[
            AnalysisEvidence(
                id=1,
                observation="The greeting is defined here.",
                path=path,
                start_line=1,
                end_line=end_line,
            )
        ],
        limitations=["Only one source file inspected."],
    )


class MockAgent:
    def __init__(self, *turns: AgentTurn | Callable[[AgentRequest], AgentTurn]) -> None:
        self.turns = iter(turns)
        self.requests: list[AgentRequest] = []

    async def agent_turn(self, request: AgentRequest) -> AgentTurn:
        self.requests.append(request)
        turn = next(self.turns)
        return turn(request) if callable(turn) else turn


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Path]]:
    roots: list[Path] = []

    def prepare(
        url: str, root: Path, max_bytes: int, deadline: float, *, cancel: Event
    ) -> str:
        assert url == REQUEST.url
        roots.append(root)
        (root / "src").mkdir(parents=True)
        (root / "src/main.py").write_text("def greet():\n    return 'hello'\n")
        (root / "src/secret.py").write_text(
            'DATABASE_PASSWORD = "synthetic-example-value"\nprint("hello")\n'
        )
        (root / "requirements.txt").write_text("example==1.0\n")
        (root / ".env").write_text("hidden")
        (root / "src/link.py").symlink_to("main.py")
        return "a" * 40

    monkeypatch.setattr(repository_checkout, "prepare_repository", prepare)
    yield roots
    assert all(not root.parent.exists() for root in roots)


def outputs(request: AgentRequest) -> dict[str, dict]:
    return {
        item["call_id"]: json.loads(item["output"])
        for item in request.input
        if item.get("type") == "function_call_output"
    }


def test_agent_api_multiple_and_sequential_calls(
    monkeypatch: pytest.MonkeyPatch, checkout: list[Path]
) -> None:
    def inspect_tree(request: AgentRequest) -> AgentTurn:
        assert checkout[0].is_dir()
        reports = outputs(request)
        assert reports["tree"]["data"]["paths"] == [
            "requirements.txt",
            "src/main.py",
            "src/secret.py",
        ]
        assert reports["deps"]["data"]["paths"] == ["requirements.txt"]
        return AgentTurn(
            calls=[
                read(),
                call("search_code", "search", query="hello", offset=0),
                call("get_file_info", "info", path="src/main.py"),
                call(
                    "get_dependencies",
                    "manifest",
                    path="requirements.txt",
                    offset=0,
                    limit=1,
                ),
            ]
        )

    def finish(request: AgentRequest) -> AgentTurn:
        reports = outputs(request)
        assert reports["read"]["data"]["lines"] == [
            "def greet():",
            "    return 'hello'",
        ]
        assert reports["info"]["data"]["language"] == "Python"
        assert reports["manifest"]["data"]["lines"] == ["example==1.0"]
        assert reports["search"]["data"]["matches"] == [
            {"path": "src/main.py", "line": 2, "text": "    return 'hello'"}
        ]
        assert "synthetic-example-value" not in repr(request.input)
        return AgentTurn(analysis=analysis())

    provider = MockAgent(
        AgentTurn(
            calls=[
                call("get_file_tree", "tree", offset=0, limit=20),
                call("get_dependencies", "deps", path=None, offset=0, limit=20),
            ]
        ),
        inspect_tree,
        finish,
    )
    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: provider)

    async def post() -> tuple[int, dict]:
        async with AsyncClient(
            transport=ASGITransport(app=create_app()), base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/api/v1/repositories/agent/analyze", json={"url": REQUEST.url}
            )
            return response.status_code, response.json()

    status, payload = asyncio.run(post())
    assert status == 200
    assert payload["analysis"]["project_name"] == "project"
    assert payload["analysis"]["evidence"][0]["end_line"] == 2
    assert payload["repository"]["commit_hash"] == "a" * 40
    assert len(checkout) == 1
    assert not checkout[0].parent.exists()


def test_agent_rejects_unsafe_paths_arguments_and_secrets(checkout: list[Path]) -> None:
    def finish(request: AgentRequest) -> AgentTurn:
        reports = outputs(request)
        assert reports["unknown"]["error"] == "Unknown tool"
        assert reports["bad"]["error"] == "Invalid tool arguments"
        assert "synthetic-unused-credential" not in repr(request.input)
        assert (
            reports["secret"]["error"] == "File withheld because it may contain secrets"
        )
        assert "synthetic-example-value" not in repr(request.input)
        for key in ("escape", "absolute", "link", "env"):
            assert "allowlist" in reports[key]["error"]
        assert reports["swapped"]["status"] == "error"
        assert "outside-secret-value" not in repr(request.input)
        return AgentTurn(analysis=analysis())

    def actions(request: AgentRequest) -> AgentTurn:
        root = checkout[0]
        # Simulate a symlink substitution after the allowlist is built.
        outside = root.parent / "outside.py"
        outside.write_text("outside-secret-value")
        (root / "src/secret.py").unlink()
        (root / "src/secret.py").symlink_to(outside)
        return AgentTurn(calls=[read("src/secret.py", "swapped")])

    provider = MockAgent(
        AgentTurn(
            calls=[
                read(),
                read("src/secret.py", "secret"),
                read("../external.py", "escape"),
                read("/etc/passwd", "absolute"),
                read("src/link.py", "link"),
                read(".env", "env"),
                call("shell", "unknown", command="synthetic-unused-credential"),
                call(
                    "read_file",
                    "bad",
                    path="src/main.py",
                    start_line="synthetic-unused-credential",
                    end_line=2,
                ),
            ]
        ),
        actions,
        finish,
    )
    asyncio.run(analyze_with_agent(REQUEST, provider, Settings()))


@pytest.mark.parametrize(
    "settings",
    [
        Settings(agent_max_iterations=1),
        Settings(agent_max_tool_calls=1),
        Settings(agent_max_context_bytes=256),
    ],
)
def test_limits_stop_agent_and_clean_up(
    checkout: list[Path], settings: Settings
) -> None:
    provider = MockAgent(AgentTurn(calls=[read(), read(call_id="read2")]))
    with pytest.raises(AgentLimitExceeded):
        asyncio.run(analyze_with_agent(REQUEST, provider, settings))
    assert not checkout[0].parent.exists()


def test_oversized_result_is_not_transmitted(checkout: list[Path]) -> None:
    def finish(request: AgentRequest) -> AgentTurn:
        result = outputs(request)["read"]
        assert result["status"] == "error"
        assert "too large" in result["error"]
        assert "A" * 500 not in repr(request.input)
        return AgentTurn(
            analysis=analysis().model_copy(
                update={
                    "evidence": [],
                    "possible_features": [],
                    "description": None,
                    "architecture_summary": None,
                }
            )
        )

    def actions(request: AgentRequest) -> AgentTurn:
        (checkout[0] / "src/main.py").write_text("A" * 500 + "\n")
        return AgentTurn(calls=[read()])

    provider = MockAgent(actions, finish)
    asyncio.run(
        analyze_with_agent(REQUEST, provider, Settings(agent_max_result_bytes=256))
    )


def test_rejects_forged_citation(checkout: list[Path]) -> None:
    provider = MockAgent(
        AgentTurn(calls=[read()]), AgentTurn(analysis=analysis(end_line=3))
    )
    with pytest.raises(LLMError) as caught:
        asyncio.run(analyze_with_agent(REQUEST, provider, Settings()))
    assert caught.value.kind is LLMErrorKind.INVALID_RESPONSE
    assert not checkout[0].parent.exists()


def test_provider_failure_still_cleans_up(checkout: list[Path]) -> None:
    def fail(request: AgentRequest) -> AgentTurn:
        raise LLMError(LLMErrorKind.UNAVAILABLE)

    with pytest.raises(LLMError):
        asyncio.run(analyze_with_agent(REQUEST, MockAgent(fail), Settings()))
    assert not checkout[0].parent.exists()


def test_clone_failure_cleans_partial_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    roots = []

    def fail(url: str, root: Path, *args: object, **kwargs: object) -> str:
        root.mkdir()
        roots.append(root)
        raise RepositoryUnavailable("Clone failed")

    monkeypatch.setattr(repository_checkout, "prepare_repository", fail)
    with pytest.raises(RepositoryUnavailable):
        asyncio.run(analyze_with_agent(REQUEST, MockAgent(), Settings()))
    assert not roots[0].parent.exists()


def test_cancellation_during_preparation_waits_for_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()
        roots = []

        def prepare(
            url: str, root: Path, max_bytes: int, deadline: float, *, cancel: Event
        ) -> str:
            root.mkdir()
            roots.append(root)
            loop.call_soon_threadsafe(entered.set)
            assert cancel.wait(timeout=2)
            assert root.exists()
            check_clone_time(deadline, cancel)
            pytest.fail("Cancelled preparation must stop")

        monkeypatch.setattr(repository_checkout, "prepare_repository", prepare)
        work = asyncio.create_task(analyze_with_agent(REQUEST, MockAgent(), Settings()))
        await asyncio.wait_for(entered.wait(), timeout=2)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert not roots[0].parent.exists()

    asyncio.run(run())


def test_deadline_cleans_checkout(
    monkeypatch: pytest.MonkeyPatch, checkout: list[Path]
) -> None:
    class WaitingProvider:
        async def agent_turn(self, request: AgentRequest) -> AgentTurn:
            assert checkout[0].exists()
            await asyncio.sleep(10)
            pytest.fail("Timeout must cancel provider")

    with pytest.raises(ScanTimedOut):
        asyncio.run(
            analyze_with_agent(
                REQUEST, WaitingProvider(), Settings(agent_timeout_seconds=0.2)
            )
        )
    assert not checkout[0].parent.exists()


def test_cancellation_during_provider_call_cleans_checkout(
    checkout: list[Path],
) -> None:
    async def run() -> None:
        entered = asyncio.Event()

        class WaitingProvider:
            async def agent_turn(self, request: AgentRequest) -> AgentTurn:
                entered.set()
                await asyncio.sleep(10)
                pytest.fail("Cancelled provider must stop")

        work = asyncio.create_task(
            analyze_with_agent(REQUEST, WaitingProvider(), Settings())
        )
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert checkout[0].exists()
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert not checkout[0].parent.exists()

    asyncio.run(run())


def test_client_disconnect_cancels_agent_and_cleans_checkout(
    monkeypatch: pytest.MonkeyPatch, checkout: list[Path]
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        messages = asyncio.Queue()

        class WaitingProvider:
            async def agent_turn(self, request: AgentRequest) -> AgentTurn:
                entered.set()
                await asyncio.sleep(10)
                pytest.fail("Disconnected client must cancel the agent")

        async def send(message: dict) -> None:
            pass

        monkeypatch.setattr(
            repositories, "get_llm_provider", lambda settings: WaitingProvider()
        )
        await messages.put(
            {
                "type": "http.request",
                "body": json.dumps({"url": REQUEST.url}).encode(),
                "more_body": False,
            }
        )
        app = create_app()
        work = asyncio.create_task(
            app(
                {
                    "type": "http",
                    "http_version": "1.1",
                    "method": "POST",
                    "scheme": "http",
                    "path": "/api/v1/repositories/agent/analyze",
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                },
                messages.get,
                send,
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=2)
        await messages.put({"type": "http.disconnect"})
        await asyncio.wait_for(work, timeout=2)
        assert len(checkout) == 1
        assert not checkout[0].parent.exists()

    asyncio.run(run())


def test_context_budget_charges_replayed_history_before_next_request(
    checkout: list[Path],
) -> None:
    from app.agent.orchestrator import json_size

    def payload_size(request: AgentRequest) -> int:
        return json_size(
            {
                "instructions": request.instructions,
                "input": request.input,
                "tools": request.tools,
            }
        )

    baseline = MockAgent(AgentTurn(calls=[read()]), AgentTurn(analysis=analysis()))
    asyncio.run(analyze_with_agent(REQUEST, baseline, Settings()))
    one_byte_short = sum(payload_size(request) for request in baseline.requests) - 1

    provider = MockAgent(AgentTurn(calls=[read()]))
    with pytest.raises(AgentLimitExceeded, match="context byte limit"):
        asyncio.run(
            analyze_with_agent(
                REQUEST, provider, Settings(agent_max_context_bytes=one_byte_short)
            )
        )
    assert len(provider.requests) == 1
    assert not checkout[-1].parent.exists()


@pytest.mark.parametrize("read_source", [False, True])
def test_python_tools_require_read_source_for_agent_citations(
    checkout: list[Path], read_source: bool
) -> None:
    def finish(request: AgentRequest) -> AgentTurn:
        symbol = outputs(request)["symbols"]["data"]["files"][0]["symbols"][0]
        assert symbol["name"] == "greet"
        assert outputs(request)["imports"]["status"] == "ok"
        assert (
            outputs(request)["structure"]["data"]["files"][0]["summary"]["functions"]
            == 1
        )
        if read_source and "read" not in outputs(request):
            return AgentTurn(calls=[read()])
        return AgentTurn(analysis=analysis())

    provider = MockAgent(
        AgentTurn(
            calls=[
                call(tool, call_id, path="src/main.py", offset=0, limit=1)
                for tool, call_id in [
                    ("get_code_symbols", "symbols"),
                    ("get_module_imports", "imports"),
                    ("get_code_structure", "structure"),
                ]
            ]
        ),
        finish,
        finish,
    )
    if read_source:
        result = asyncio.run(analyze_with_agent(REQUEST, provider, Settings()))
        assert result.analysis.evidence[0].path == "src/main.py"
    else:
        with pytest.raises(LLMError) as caught:
            asyncio.run(analyze_with_agent(REQUEST, provider, Settings()))
        assert caught.value.kind is LLMErrorKind.INVALID_RESPONSE


def test_architecture_tool_produces_no_citable_ranges(checkout: list[Path]) -> None:
    def inspect_graph(request: AgentRequest) -> AgentTurn:
        report = outputs(request)["graph"]
        assert report["status"] == "ok"
        assert report["sources"] == []
        assert [node["path"] for node in report["data"]["nodes"]] == [
            "src/main.py",
            "src/secret.py",
        ]
        return AgentTurn(analysis=analysis())

    provider = MockAgent(
        AgentTurn(
            calls=[call("get_architecture_graph", "graph", max_nodes=8, max_edges=8)]
        ),
        inspect_graph,
    )
    with pytest.raises(LLMError) as caught:
        asyncio.run(analyze_with_agent(REQUEST, provider, Settings()))
    assert caught.value.kind is LLMErrorKind.INVALID_RESPONSE
    assert not checkout[0].parent.exists()
