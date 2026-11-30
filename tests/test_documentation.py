import asyncio
import json
from pathlib import Path
from threading import Event
from time import monotonic

import httpx
import pytest

from app.agent.schemas import AgentRequest, AgentTurn, ToolCall
from app.analysis.architecture import render_mermaid
from app.api import repositories
from app.core.scan_limits import ScanLimitExceeded
from app.documentation.markdown import render_documentation
from app.llm.errors import LLMError, LLMErrorKind
from app.main import create_app
from app.schemas.analysis import AnalysisEvidence, AnalysisHypothesis, ProjectAnalysis
from app.schemas.repository import FileInfo, RepositoryInfo, RepositoryScanResult
from app.services import repository_checkout
from app.services.architecture import architecture_graph
from app.services.python_analysis import PythonAnalysisService

URL = "https://github.com/example/documentation"
ENDPOINT = "/api/v1/repositories/documentation"
COMMIT = "a" * 40


def analysis(**updates: object) -> ProjectAnalysis:
    values = {
        "project_name": "Untrusted project name",
        "purpose": "Explain the example",
        "description": "Demonstrates a local import",
        "languages": ["Invented language"],
        "detected_technologies": ["Example Toolkit"],
        "architecture_summary": "The entry file delegates a calculation",
        "possible_features": [
            AnalysisHypothesis(hypothesis="May be an example", evidence_ids=[1])
        ],
        "evidence": [
            AnalysisEvidence(
                id=1,
                path="main.py",
                start_line=1,
                end_line=2,
                observation="Imports a helper",
            )
        ],
        "limitations": ["Only the entry file was read"],
    }
    return ProjectAnalysis.model_validate({**values, **updates})


def scan_for(files: dict[str, str]) -> RepositoryScanResult:
    return RepositoryScanResult(
        repository=RepositoryInfo(
            url=f"{URL}.git", owner="example", name="documentation", commit_hash=COMMIT
        ),
        files=[
            FileInfo(path=path, size_bytes=len(text.encode()))
            for path, text in files.items()
        ],
        directories=[],
        file_count=len(files),
        languages={"Python": sum(path.endswith(".py") for path in files)}
        if files
        else {},
        readme_files=[],
        dependency_files=[path for path in files if path.endswith("pyproject.toml")],
    )


def test_documentation_sections_links_facts_and_hypotheses() -> None:
    files = {
        "main.py": "import helper\nprint(helper.value)\n",
        "helper.py": "value = 4\n",
        "pyproject.toml": "[project]\n",
    }
    graph = architecture_graph(
        PythonAnalysisService(files, files.__getitem__, monotonic() + 5)
    )
    result = render_documentation(
        scan_for(files),
        analysis(),
        graph,
        render_mermaid(graph),
        lambda path: files[path].splitlines(),
    )
    for heading in (
        "Назначение",
        "Функциональность",
        "Языки и технологии",
        "Архитектура и компоненты",
        "Диаграмма зависимостей",
        "Структура исходного кода",
        "Известные ограничения",
        "Источники и доказательства",
    ):
        assert f"## {heading}\n" in result.markdown
    assert result.markdown.startswith("# documentation\n")
    assert "**Гипотеза модели.** Explain the example" in result.markdown
    assert "**Гипотеза модели.** Example Toolkit" in result.markdown
    assert "Манифест Python" in result.markdown
    assert "Invented language" not in result.markdown
    assert "flowchart TD" in result.markdown
    assert [source.url for source in result.sources] == [
        f"{URL}/blob/{COMMIT}/main.py#L1-L2",
        f"{URL}/blob/{COMMIT}/main.py#L1-L1",
    ]
    assert not result.warnings


def test_documentation_empty_data_and_partial_architecture() -> None:
    files = {"broken.py": "def broken(:\n"}
    graph = architecture_graph(
        PythonAnalysisService(files, files.__getitem__, monotonic() + 5)
    )
    result = render_documentation(
        scan_for(files),
        analysis(
            purpose=None,
            description=None,
            architecture_summary=None,
            evidence=[],
            detected_technologies=[],
            possible_features=[],
            limitations=[],
        ),
        graph,
        render_mermaid(graph),
        lambda path: files[path].splitlines(),
    )
    assert not result.sources
    assert result.markdown.count("Недостаточно подтверждённых данных.") >= 4
    assert any("граф неполон" in warning for warning in result.warnings)
    assert "Подтверждённых локальных импортов в выдаче нет." in result.markdown


def test_markdown_escaping_sources_and_sensitive_text() -> None:
    path = "src/a #)[é].py"
    files = {
        path: "pass\n",
        ".hidden/a.py": "pass\n",
        "../outside.py": "pass\n",
    }
    graph = architecture_graph(
        PythonAnalysisService([], files.__getitem__, monotonic() + 5)
    )
    inspected = []

    def read(file: str) -> list[str]:
        inspected.append(file)
        return files[file].splitlines()

    result = render_documentation(
        scan_for(files),
        analysis(
            description="x\n## [link](https://evil.invalid) <img src=x> ``` &nbsp;",
            limitations=["PASSWORD=placeholder-local-fixture", "The file .hidden/a.py"],
            evidence=[
                AnalysisEvidence(
                    id=1, path=path, start_line=1, end_line=1, observation="One"
                ),
                AnalysisEvidence(
                    id=2, path=path, start_line=1, end_line=4, observation="Invalid"
                ),
                AnalysisEvidence(
                    id=3,
                    path=".hidden/a.py",
                    start_line=1,
                    end_line=1,
                    observation="Hidden",
                ),
                AnalysisEvidence(
                    id=4,
                    path="../outside.py",
                    start_line=1,
                    end_line=1,
                    observation="Traversal",
                ),
            ],
        ),
        graph,
        render_mermaid(graph),
        read,
    )
    assert inspected == [path]
    assert len(result.sources) == 1
    assert result.sources[0].url == (
        f"{URL}/blob/{COMMIT}/src/a%20%23%29%5B%C3%A9%5D.py#L1-L1"
    )
    assert "&#91;link&#93;" in result.markdown
    assert "https://evil.invalid" not in result.markdown
    assert "<img" not in result.markdown
    assert "&nbsp;" not in result.markdown
    for text in (".hidden", "outside.py", "placeholder-local-fixture", "Invalid"):
        assert text not in result.markdown
    assert any("не прошла проверку" in warning for warning in result.warnings)


def test_invalid_diagram_and_document_size() -> None:
    files = {"main.py": "pass\n"}
    graph = architecture_graph(
        PythonAnalysisService(files, files.__getitem__, monotonic() + 5)
    )
    diagram = render_mermaid(graph).model_copy(update={"code": "```\n## Fake heading"})
    result = render_documentation(
        scan_for(files), analysis(), graph, diagram, lambda _: ["pass"]
    )
    assert "Fake heading" not in result.markdown
    assert any("Диаграмма опущена" in warning for warning in result.warnings)
    with pytest.raises(ScanLimitExceeded):
        render_documentation(
            scan_for(files),
            analysis(),
            graph,
            diagram,
            lambda _: ["pass"],
            max_bytes=300,
        )


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    roots: list[Path] = []

    def prepare(
        url: str, root: Path, max_bytes: int, deadline: float, *, cancel: Event
    ) -> str:
        assert url == f"{URL}.git"
        roots.append(root)
        root.mkdir()
        (root / "main.py").write_text("import helper\nprint(helper.value)\n")
        (root / "helper.py").write_text("value = 4\n")
        (root / ".internal").mkdir()
        (root / ".internal/hidden.py").write_text("hidden = 'private fixture'\n")
        return COMMIT

    monkeypatch.setattr(repository_checkout, "prepare_repository", prepare)
    return roots


async def post_documentation() -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://testserver"
    ) as client:
        return await client.post(ENDPOINT, json={"url": URL})


def test_api_without_key_fails_before_checkout(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert asyncio.run(post_documentation()).status_code == 503
    assert not checkout


def test_api_reuses_checkout_for_agent_graph_and_sources(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    class Provider:
        turns = 0

        async def agent_turn(self, request: AgentRequest) -> AgentTurn:
            self.turns += 1
            assert len(checkout) == 1 and checkout[0].exists()
            assert ".internal" not in repr(request.input)
            if self.turns == 1:
                return AgentTurn(
                    calls=[
                        ToolCall(
                            name="get_file_tree",
                            call_id="tree",
                            arguments=json.dumps({"offset": 0, "limit": 10}),
                        )
                    ]
                )
            if self.turns == 2:
                return AgentTurn(
                    calls=[
                        ToolCall(
                            name="read_file",
                            call_id="read",
                            arguments=json.dumps(
                                {"path": "main.py", "start_line": 1, "end_line": 2}
                            ),
                        )
                    ]
                )
            return AgentTurn(analysis=analysis())

    provider = Provider()
    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: provider)
    response = asyncio.run(post_documentation())
    assert response.status_code == 200
    payload = response.json()
    assert payload["repository"]["commit_hash"] == COMMIT
    assert ".internal" not in payload["markdown"]
    assert "flowchart TD" in payload["markdown"]
    assert {source["kind"] for source in payload["sources"]} == {"agent", "import"}
    assert len(checkout) == 1 and not checkout[0].parent.exists()


def test_api_llm_error_cleans_checkout(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    class Provider:
        async def agent_turn(self, request: AgentRequest) -> AgentTurn:
            raise LLMError(LLMErrorKind.UNAVAILABLE)

    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: Provider())
    assert asyncio.run(post_documentation()).status_code == 502
    assert len(checkout) == 1 and not checkout[0].parent.exists()


def test_api_cancellation_cleans_checkout(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    async def run() -> None:
        entered = asyncio.Event()

        class Provider:
            async def agent_turn(self, request: AgentRequest) -> AgentTurn:
                entered.set()
                await asyncio.sleep(10)
                pytest.fail("Cancelled agent should stop")

        monkeypatch.setattr(
            repositories, "get_llm_provider", lambda settings: Provider()
        )
        request = asyncio.create_task(post_documentation())
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert checkout[0].exists()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert not checkout[0].parent.exists()

    asyncio.run(run())


def test_api_timeout_cleans_checkout(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    class Provider:
        async def agent_turn(self, request: AgentRequest) -> AgentTurn:
            await asyncio.sleep(10)
            pytest.fail("Timed-out agent should stop")

    monkeypatch.setenv("REPOAGENT_AGENT_TIMEOUT_SECONDS", "0.5")
    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: Provider())
    assert asyncio.run(post_documentation()).status_code == 504
    assert len(checkout) == 1 and not checkout[0].parent.exists()
