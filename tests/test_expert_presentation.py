import asyncio
from io import BytesIO
from pathlib import Path
from threading import Event

import httpx
import pytest
from pptx import Presentation

from app.agent.schemas import AgentRequest, AgentTurn, ToolCall
from app.api import repositories
from app.core.scan_limits import ScanLimitExceeded
from app.llm.errors import LLMError, LLMErrorKind
from app.main import create_app
from app.presentations import service
from app.presentations.powerpoint import PPTX_MEDIA_TYPE, render_pptx
from app.schemas.analysis import AnalysisEvidence, ProjectAnalysis
from app.schemas.presentation import (
    PresentationEvidence,
    PresentationPoint,
    PresentationSlide,
)
from app.schemas.repository import RepositoryInfo
from app.services import repository_checkout

URL = "https://github.com/example/technical"
BASE = "/api/v1/repositories/presentations"
COMMIT = "a" * 40


def analysis() -> ProjectAnalysis:
    return ProjectAnalysis(
        project_name="untrusted title",
        purpose="Guaranteed safe",
        description="One billion operations per second",
        languages=[],
        detected_technologies=["Unknown tool"],
        architecture_summary="Ready for production",
        possible_features=[],
        evidence=[
            AnalysisEvidence(
                id=1,
                path="main.py",
                start_line=3,
                end_line=4,
                observation="Fictional performance benchmark",
            )
        ],
        limitations=[],
    )


class Provider:
    turns = 0

    async def agent_turn(self, request: AgentRequest) -> AgentTurn:
        self.turns += 1
        if self.turns == 1:
            return AgentTurn(
                calls=[
                    ToolCall(
                        name="read_file",
                        call_id="read",
                        arguments='{"path":"main.py","start_line":3,"end_line":4}',
                    ),
                ]
            )
        return AgentTurn(analysis=analysis())


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    roots: list[Path] = []

    def prepare(
        url: str, root: Path, max_bytes: int, deadline: float, *, cancel: Event
    ) -> str:
        assert url == f"{URL}.git"
        roots.append(root)
        root.mkdir()
        (root / "main.py").write_text(
            "import helper\nimport fastapi\nasync def приветствие():\n    pass\n",
            encoding="utf-8",
        )
        (root / "helper.py").write_text("class Helper: pass\n")
        (root / "README.md").write_text("Technical fixture\n")
        (root / "pyproject.toml").write_text("[project]\n")
        (root / ".env").write_text("SHOULD_NOT_APPEAR=synthetic-fixture\n")
        return COMMIT

    monkeypatch.setattr(repository_checkout, "prepare_repository", prepare)
    return roots


async def post(path: str) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://testserver"
    ) as client:
        return await client.post(f"{BASE}/{path}", json={"url": URL})


def deck_links(slide: object) -> set[str]:
    return {
        run.hyperlink.address
        for shape in slide.shapes
        if shape.has_text_frame
        for paragraph in shape.text_frame.paragraphs
        for run in paragraph.runs
        if run.hyperlink.address
    }


def test_expert_sections_use_verified_ast_imports_and_agent_ranges(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    provider = Provider()
    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: provider)
    response = asyncio.run(post("expert"))
    assert response.status_code == 200
    payload = response.json()
    slides = {slide["kind"]: slide for slide in payload["presentation"]["slides"]}
    assert list(slides) == [
        "overview",
        "structure",
        "technology",
        "architecture",
        "symbols",
        "dependencies",
        "risks",
        "assessment",
    ]
    assert slides["overview"]["title"] == "technical"
    symbol = slides["symbols"]["bullets"][0]
    assert "приветствие (async)" in symbol["text"]
    assert symbol["status"] == "fact"
    assert symbol["sources"][0]["kind"] == "symbol"
    assert symbol["sources"][0]["url"] == f"{URL}/blob/{COMMIT}/main.py#L3-L4"
    edge = slides["architecture"]["bullets"][0]
    assert "main.py → helper.py" in edge["text"]
    assert edge["sources"][0]["url"] == f"{URL}/blob/{COMMIT}/main.py#L1-L1"
    assert (
        "без найденной локальной цели" in slides["dependencies"]["bullets"][0]["text"]
    )
    assert slides["assessment"]["bullets"][-1]["status"] == "unknown"
    assert "Данные отсутствуют" in payload["markdown_preview"]
    for text in (
        "Guaranteed safe",
        "One billion",
        "Unknown tool",
        "Ready for production",
        "Fictional performance",
        "SHOULD_NOT_APPEAR",
    ):
        assert text not in response.text
    assert provider.turns == 2
    assert len(checkout) == 1 and not checkout[0].parent.exists()


@pytest.mark.parametrize(
    ("kind", "label", "diagram_slide"),
    [
        ("investor", "Инвесторский обзор", 4),
        ("expert", "Технический разбор", 3),
    ],
)
def test_pptx_routes_open_all_slides_and_verified_links(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
    kind: str,
    label: str,
    diagram_slide: int,
) -> None:
    provider = Provider()
    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: provider)
    response = asyncio.run(post(f"{kind}/pptx"))
    assert response.status_code == 200
    assert response.headers["content-type"] == PPTX_MEDIA_TYPE
    assert (
        response.headers["content-disposition"] == f'attachment; filename="{kind}.pptx"'
    )
    deck = Presentation(BytesIO(response.content))
    assert len(deck.slides) == 8
    assert deck.slide_width * 9 == deck.slide_height * 16
    texts = [
        shape.text
        for slide in deck.slides
        for shape in slide.shapes
        if shape.has_text_frame
    ]
    assert label in texts
    assert "technical" in texts
    assert "→" in [shape.text for shape in deck.slides[diagram_slide].shapes]
    assert f"{URL}/blob/{COMMIT}/main.py#L1-L1" in deck_links(
        deck.slides[diagram_slide]
    )
    expected = f"{URL}/blob/{COMMIT}/main.py#L3-L4"
    assert expected in set().union(*(deck_links(slide) for slide in deck.slides))
    assert provider.turns == 2
    assert len(checkout) == 1 and not checkout[0].parent.exists()


def test_long_cyrillic_and_untrusted_links_are_bounded() -> None:
    repository = RepositoryInfo(
        url=f"{URL}.git", owner="example", name="technical", commit_hash=COMMIT
    )
    unsafe = PresentationEvidence(
        kind="agent",
        path="main.py",
        start_line=1,
        end_line=1,
        url="https://example.org/unsafe",
    )
    slides = [
        PresentationSlide(
            title="Ш" * 100,
            kind="overview",
            bullets=[
                PresentationPoint(status=status, text="Ж" * 220, sources=[unsafe])
                for status in ("fact", "hypothesis", "unknown", "fact")
            ],
        )
    ]
    deck = Presentation(BytesIO(render_pptx(repository, slides, label="Кириллица")))
    slide = deck.slides[0]
    assert all(
        shape.left + shape.width <= deck.slide_width
        and shape.top + shape.height <= deck.slide_height
        for shape in slide.shapes
    )
    text = [shape.text for shape in slide.shapes if shape.has_text_frame]
    assert "Кириллица" in text
    assert any(line.startswith("Ш") and len(line.splitlines()) <= 3 for line in text)
    assert any(line.startswith("Ж") and len(line.splitlines()) <= 4 for line in text)
    assert not deck_links(slide)
    with pytest.raises(ScanLimitExceeded, match="PowerPoint"):
        render_pptx(repository, slides, label="Кириллица", max_bytes=64)


def test_partial_graph_uses_text_and_reports_limits(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    from app.services import repository_artifacts

    original = repository_artifacts.architecture_graph

    def graph(*args: object, **kwargs: object) -> object:
        return original(*args, **kwargs).model_copy(update={"partial": True})

    monkeypatch.setattr(repository_artifacts, "architecture_graph", graph)
    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: Provider())
    response = asyncio.run(post("expert"))
    assert any("неполностью" in warning for warning in response.json()["warnings"])
    response = asyncio.run(post("expert/pptx"))
    deck = Presentation(BytesIO(response.content))
    text = [shape.text for shape in deck.slides[3].shapes if shape.has_text_frame]
    assert "→" not in text
    assert any("Локальный импорт main.py → helper.py." in line for line in text)
    assert len(checkout) == 2 and all(not root.parent.exists() for root in checkout)


@pytest.mark.parametrize("path", ["expert", "expert/pptx", "investor/pptx"])
def test_new_routes_require_key_before_checkout(
    monkeypatch: pytest.MonkeyPatch, checkout: list[Path], path: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert asyncio.run(post(path)).status_code == 503
    assert not checkout


def test_llm_failure_cleans_expert_export(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    class FailingProvider:
        async def agent_turn(self, request: AgentRequest) -> AgentTurn:
            raise LLMError(LLMErrorKind.UNAVAILABLE)

    monkeypatch.setattr(
        repositories, "get_llm_provider", lambda settings: FailingProvider()
    )
    assert asyncio.run(post("expert/pptx")).status_code == 502
    assert len(checkout) == 1 and not checkout[0].parent.exists()


def test_cancelled_export_waits_for_worker_before_checkout_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        release = Event()
        loop = asyncio.get_running_loop()

        def wait_in_renderer(*args: object, **kwargs: object) -> bytes:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=2)
            assert checkout[0].exists()
            return b"discarded"

        monkeypatch.setattr(service, "render_pptx", wait_in_renderer)
        monkeypatch.setattr(
            repositories, "get_llm_provider", lambda settings: Provider()
        )
        work = asyncio.create_task(post("expert/pptx"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        work.cancel()
        assert checkout[0].exists()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert not checkout[0].parent.exists()

    asyncio.run(run())
