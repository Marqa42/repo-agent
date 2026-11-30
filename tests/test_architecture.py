import asyncio
from pathlib import Path
from threading import Event
from time import monotonic

import httpx
import pytest

from app.analysis.architecture import render_mermaid
from app.api import repositories
from app.core.scan_limits import ScanTimedOut
from app.main import create_app
from app.schemas.architecture import ArchitectureGraph, ArchitectureNode
from app.services import architecture, repository_checkout
from app.services.architecture import architecture_graph
from app.services.python_analysis import PythonAnalysisService
from app.tools.git_repository import RepositoryUnavailable

URL = "https://github.com/example/architecture"
ENDPOINT = "/api/v1/repositories/architecture"


def graph_for(
    files: dict[str, str],
    *,
    max_nodes: int = 128,
    max_edges: int = 512,
    max_unresolved: int = 128,
) -> ArchitectureGraph:
    service = PythonAnalysisService(files, files.__getitem__, monotonic() + 5)
    return architecture_graph(
        service, max_nodes=max_nodes, max_edges=max_edges, max_unresolved=max_unresolved
    )


def test_graph_groups_regular_packages_and_keeps_cycles() -> None:
    graph = graph_for(
        {
            "src/pkg/a.py": "from .b import name\nimport pkg.b\n",
            "src/pkg/b.py": "from .a import name\n",
            "src/pkg/__init__.py": "",
            "main.py": "from pkg import a\n",
        }
    )

    assert [node.path for node in graph.nodes] == [
        "main.py",
        "src/pkg/__init__.py",
        "src/pkg/a.py",
        "src/pkg/b.py",
    ]
    assert graph.groups[0].model_dump() == {
        "package": "pkg",
        "path": "src/pkg/__init__.py",
        "members": ["src/pkg/__init__.py", "src/pkg/a.py", "src/pkg/b.py"],
    }
    assert [(edge.source, edge.target, edge.occurrences) for edge in graph.edges] == [
        ("main.py", "src/pkg/__init__.py", 1),
        ("src/pkg/a.py", "src/pkg/b.py", 2),
        ("src/pkg/b.py", "src/pkg/a.py", 1),
    ]
    a = graph.nodes[2]
    assert a.incoming == a.outgoing == ["src/pkg/b.py"]
    assert graph.edges[1].location.start_line == 1
    assert not graph.partial


def test_unresolved_and_unreadable_records_never_create_edges() -> None:
    graph = graph_for(
        {
            "app.py": "import missing\nimport conflict\nimport sys\n",
            "conflict.py": "",
            "src/conflict.py": "",
            "broken.py": "def broken(:\n",
        }
    )
    assert not graph.edges
    assert [item.module for item in graph.unresolved_imports] == [
        "missing",
        "conflict",
        "sys",
    ]
    assert graph.partial
    assert [(warning.path, warning.code) for warning in graph.warnings] == [
        ("broken.py", "syntax"),
    ]


def test_graph_limits_report_omissions_and_consistent_adjacency() -> None:
    graph = graph_for(
        {
            "a.py": "import b, c\nimport missing_one, missing_two\n",
            "b.py": "import a\n",
            "c.py": "",
            "d.py": "",
        },
        max_nodes=2,
        max_edges=1,
        max_unresolved=1,
    )
    assert graph.partial
    assert (
        graph.omitted_nodes,
        graph.omitted_edges,
        graph.omitted_unresolved_imports,
    ) == (
        2,
        2,
        1,
    )
    assert graph.warnings[0].code == "graph_limit"
    assert len(graph.unresolved_imports) == 1
    assert [(edge.source, edge.target) for edge in graph.edges] == [("a.py", "b.py")]
    assert graph.nodes[0].incoming == []
    assert graph.nodes[0].outgoing == ["b.py"]
    assert graph.nodes[1].incoming == ["a.py"]
    assert graph.nodes[1].outgoing == []


def test_mermaid_stable_escapes_labels_and_reports_diagram_limits() -> None:
    graph = graph_for({"a.py": "import b\n", "b.py": "import a\n", "z.py": ""})
    graph.nodes.append(
        ArchitectureNode(path='unsafe"]\nclick n0 "javascript:evil<>"\u202e.py')
    )
    diagram = render_mermaid(graph)
    assert diagram.code.count("\n") == 6
    assert "unsafe U+0022  U+005D  U+000A click" in diagram.code
    assert 'click n0 "' not in diagram.code
    assert "javascript:" not in diagram.code
    assert "\u202e" not in diagram.code
    assert "n0 --> n1" in diagram.code and "n1 --> n0" in diagram.code
    reversed_graph = graph.model_copy(
        update={
            "nodes": list(reversed(graph.nodes)),
            "edges": list(reversed(graph.edges)),
        }
    )
    assert render_mermaid(reversed_graph) == diagram
    smaller = render_mermaid(graph, max_nodes=2, max_edges=1)
    assert smaller.omitted_nodes == 2
    assert smaller.omitted_edges == 1
    assert smaller.code.count("-->") == 1
    smallest = render_mermaid(graph, max_nodes=1)
    assert smallest.omitted_edges == 2
    assert "-->" not in smallest.code


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    roots: list[Path] = []

    def prepare(
        url: str, root: Path, max_bytes: int, deadline: float, *, cancel: Event
    ) -> str:
        assert url == f"{URL}.git"
        roots.append(root)
        root.mkdir()
        (root / "a.py").write_text("import b\n")
        (root / "b.py").write_text("import a\n")
        (root / "symlink.py").symlink_to("b.py")
        (root / "sensitive.py").write_text(
            'PASSWORD = "fake-fixture-value"\nimport a\n'
        )
        return "a" * 40

    monkeypatch.setattr(repository_checkout, "prepare_repository", prepare)
    return roots


def post_architecture(url: str = URL) -> httpx.Response:
    async def post() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()),
            base_url="http://testserver",
        ) as client:
            return await client.post(ENDPOINT, json={"url": url})

    return asyncio.run(post())


def test_api_works_without_llm_and_cleans_checkout(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    def unexpected_provider(*args: object) -> None:
        pytest.fail("Architecture analysis should not call a model")

    monkeypatch.setattr(repositories, "get_llm_provider", unexpected_provider)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = post_architecture()
    assert response.status_code == 200
    payload = response.json()
    assert payload["repository"]["commit_hash"] == "a" * 40
    assert payload["mermaid"]["code"].startswith("flowchart TD")
    assert [node["path"] for node in payload["graph"]["nodes"]] == [
        "a.py",
        "b.py",
        "sensitive.py",
    ]
    assert payload["graph"]["partial"]
    assert [warning["path"] for warning in payload["graph"]["warnings"]] == [
        "sensitive.py"
    ]
    assert "fake-fixture-value" not in response.text
    assert len(checkout) == 1
    assert not checkout[0].parent.exists()


def test_api_rejects_non_github_without_checkout(checkout: list[Path]) -> None:
    response = post_architecture("https://example.org/user/repo")
    assert response.status_code == 422
    assert not checkout


def test_api_cleans_up_when_clone_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    roots: list[Path] = []

    def fail(url: str, root: Path, *args: object, **kwargs: object) -> str:
        roots.append(root)
        root.mkdir()
        raise RepositoryUnavailable("Clone failed")

    monkeypatch.setattr(repository_checkout, "prepare_repository", fail)
    assert post_architecture().status_code == 502
    assert not roots[0].parent.exists()


def test_api_cancels_worker_and_cleans_checkout(
    monkeypatch: pytest.MonkeyPatch,
    checkout: list[Path],
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()

        def pause(python: PythonAnalysisService, *, cancel: Event) -> ArchitectureGraph:
            loop.call_soon_threadsafe(entered.set)
            assert cancel.wait(timeout=2)
            assert checkout[0].exists()
            raise ScanTimedOut("Cancelled")

        monkeypatch.setattr(architecture, "architecture_graph", pause)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()),
            base_url="http://testserver",
        ) as client:
            request = asyncio.create_task(client.post(ENDPOINT, json={"url": URL}))
            await asyncio.wait_for(entered.wait(), timeout=2)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        assert not checkout[0].parent.exists()

    asyncio.run(run())
