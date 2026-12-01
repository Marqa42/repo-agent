import asyncio
from pathlib import Path
from threading import Event
from time import monotonic

import httpx
import pytest
from pydantic import ValidationError

from app.agent.schemas import AgentRequest, AgentTurn, ToolCall
from app.api import repositories
from app.core.scan_limits import ScanLimitExceeded
from app.llm.errors import LLMError, LLMErrorKind
from app.main import create_app
from app.presentations.investor import render_investor_presentation
from app.schemas.analysis import AnalysisEvidence, AnalysisHypothesis, ProjectAnalysis
from app.schemas.presentation import MAX_POINT_TEXT, MAX_TITLE, PresentationSlide
from app.schemas.repository import FileInfo, RepositoryInfo, RepositoryScanResult
from app.services import repository_checkout
from app.services.architecture import architecture_graph
from app.services.python_analysis import PythonAnalysisService

URL = "https://github.com/example/investor"
ENDPOINT = "/api/v1/repositories/presentations/investor"
COMMIT = "a" * 40
FILES = {
    "main.py": "import helper\nfrom fastapi import FastAPI\n",
    "helper.py": "value = 4\n",
    "tests/test_main.py": "pass\n",
    "pyproject.toml": "[project]\n",
}


def scan_for(files: dict[str, str], name: str = "investor") -> RepositoryScanResult:
    return RepositoryScanResult(
        repository=RepositoryInfo(
            url=f"{URL}.git", owner="example", name=name, commit_hash=COMMIT
        ),
        files=[
            FileInfo(
                path=path,
                size_bytes=len(text.encode()),
                language="Python" if path.endswith(".py") else None,
            )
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


def analysis(*evidence: AnalysisEvidence) -> ProjectAnalysis:
    return ProjectAnalysis(
        project_name="unverified title",
        description="Revenue: 987654 dollars with 500 clients",
        purpose="Commercial markets guaranteed",
        languages=["unverified language"],
        detected_technologies=["Imaginary toolkit"],
        possible_features=[
            AnalysisHypothesis(hypothesis="Fundraising target 54321", evidence_ids=[1])
        ]
        if evidence
        else [],
        architecture_summary="Guaranteed performance for large banks",
        evidence=list(evidence),
        limitations=["unverified limitation"],
    )


def main_evidence(path: str = "main.py") -> AnalysisEvidence:
    return AnalysisEvidence(
        id=1, path=path, start_line=1, end_line=2, observation="Helper import"
    )


def test_deterministic_structure_claim_status_and_source_links() -> None:
    scan = scan_for(FILES)
    graph = architecture_graph(
        PythonAnalysisService(FILES, FILES.__getitem__, monotonic() + 5)
    )

    def read(path: str) -> list[str]:
        return FILES[path].splitlines()

    result = render_investor_presentation(scan, analysis(main_evidence()), graph, read)
    assert result == render_investor_presentation(
        scan, analysis(main_evidence()), graph, read
    )
    slides = {slide.kind: slide for slide in result.presentation.slides}
    assert list(slides) == [
        "overview",
        "problem",
        "solution",
        "technology",
        "architecture",
        "readiness",
        "risks",
        "potential",
    ]
    assert slides["overview"].title == "investor"
    assert slides["problem"].bullets[0].status == "unknown"
    solution = slides["solution"].bullets[0]
    assert solution.status == "hypothesis"
    assert "HTTP API" in solution.text
    assert solution.sources[0].url == f"{URL}/blob/{COMMIT}/main.py#L2-L2"
    architecture = slides["architecture"].bullets[0]
    assert architecture.status == "fact"
    assert architecture.sources[0].url == f"{URL}/blob/{COMMIT}/main.py#L1-L1"
    assert (
        slides["potential"].bullets[0].sources[0].url
        == f"{URL}/blob/{COMMIT}/main.py#L1-L2"
    )
    assert slides["readiness"].bullets[1].status == "unknown"
    assert "Манифест Python" in result.markdown_preview
    assert "Требует подтверждения" in result.markdown_preview
    assert "Данные отсутствуют" in result.markdown_preview
    assert "Финансы, рынок, клиенты, команда" in slides["risks"].bullets[-1].text
    for text in (
        "987654",
        "500 clients",
        "54321",
        "Guaranteed performance",
        "Imaginary toolkit",
    ):
        assert text not in result.model_dump_json()


def test_empty_and_partial_analysis_make_uncertainty_explicit() -> None:
    files = {"broken.py": "def broken(:\n"}
    graph = architecture_graph(
        PythonAnalysisService(files, files.__getitem__, monotonic() + 5)
    )
    result = render_investor_presentation(
        scan_for(files), analysis(), graph, lambda path: files[path].splitlines()
    )
    assert any("анализ неполон" in warning for warning in result.warnings)
    assert "Подтверждённый перечень функций" in result.markdown_preview
    assert "Архитектурный граф неполон" in result.markdown_preview
    assert all(
        not point.sources
        for slide in result.presentation.slides
        for point in slide.bullets
    )


def test_links_reject_invalid_ranges_and_markdown_is_escaped() -> None:
    path = "src/a #)[é].py"
    files = {path: "pass\npass\n", ".hidden/file.py": "pass\n"}
    graph = architecture_graph(
        PythonAnalysisService([], files.__getitem__, monotonic() + 5)
    )
    report = analysis(
        main_evidence(path),
        AnalysisEvidence(
            id=2, path=path, start_line=1, end_line=40, observation="Invalid"
        ),
        AnalysisEvidence(
            id=3, path=".hidden/file.py", start_line=1, end_line=1, observation="Hidden"
        ),
    )
    reads = []

    def read(path: str) -> list[str]:
        reads.append(path)
        return files[path].splitlines()

    result = render_investor_presentation(
        scan_for(files, name="[a](https://evil.invalid)\n<svg>"), report, graph, read
    )
    sources = result.presentation.slides[-1].bullets[0].sources
    assert len(sources) == 1
    assert sources[0].url == f"{URL}/blob/{COMMIT}/src/a%20%23%29%5B%C3%A9%5D.py#L1-L2"
    assert reads == [path]
    assert "https://evil.invalid" not in result.markdown_preview
    assert "<svg>" not in result.markdown_preview
    assert "&#91;a&#93;" in result.markdown_preview
    assert ".hidden" not in result.model_dump_json()
    assert any(
        "ссылок агентного анализа исключена" in warning for warning in result.warnings
    )


def test_length_and_byte_limits() -> None:
    path = "prefix/" + "x" * 230 + ".py"
    files = {path: "import helper\n", "helper.py": ""}
    graph = architecture_graph(
        PythonAnalysisService(files, files.__getitem__, monotonic() + 5)
    )
    scan = scan_for(files, name="x" * (MAX_TITLE + 50))

    def read(path: str) -> list[str]:
        return files[path].splitlines()

    result = render_investor_presentation(scan, analysis(), graph, read)
    assert len(result.presentation.slides[0].title) == MAX_TITLE
    assert len(result.presentation.slides[4].bullets[0].text) <= MAX_POINT_TEXT
    with pytest.raises(ScanLimitExceeded):
        render_investor_presentation(scan, analysis(), graph, read, max_bytes=100)
    with pytest.raises(ValidationError):
        data = result.presentation.slides[0].model_dump()
        data["title"] = "x" * (MAX_TITLE + 1)
        PresentationSlide.model_validate(data)


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    roots: list[Path] = []

    def prepare(
        url: str, root: Path, max_bytes: int, deadline: float, *, cancel: Event
    ) -> str:
        assert url == f"{URL}.git"
        roots.append(root)
        root.mkdir()
        for name, content in FILES.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        (root / ".internal.py").write_text("pass\n")
        return COMMIT

    monkeypatch.setattr(repository_checkout, "prepare_repository", prepare)
    return roots


async def post_investor() -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://testserver"
    ) as client:
        return await client.post(ENDPOINT, json={"url": URL})


def test_api_runs_one_agent_on_one_checkout_and_cleans_up(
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
                            name="read_file",
                            call_id="read",
                            arguments='{"path":"main.py","start_line":1,"end_line":2}',
                        )
                    ]
                )
            return AgentTurn(analysis=analysis(main_evidence()))

    provider = Provider()
    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: provider)
    response = asyncio.run(post_investor())
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {
        "repository",
        "presentation",
        "markdown_preview",
        "warnings",
    }
    assert len(payload["presentation"]["slides"]) == 8
    assert payload["repository"]["commit_hash"] == COMMIT
    assert provider.turns == 2
    assert len(checkout) == 1 and not checkout[0].parent.exists()


def test_api_requires_key_before_checkout(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert asyncio.run(post_investor()).status_code == 503
    assert not checkout


def test_llm_failure_cleans_checkout(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    class Provider:
        async def agent_turn(self, request: AgentRequest) -> AgentTurn:
            raise LLMError(LLMErrorKind.UNAVAILABLE)

    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: Provider())
    assert asyncio.run(post_investor()).status_code == 502
    assert len(checkout) == 1 and not checkout[0].parent.exists()


def test_client_cancellation_cleans_checkout(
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
        work = asyncio.create_task(post_investor())
        await asyncio.wait_for(entered.wait(), timeout=2)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert len(checkout) == 1 and not checkout[0].parent.exists()

    asyncio.run(run())
