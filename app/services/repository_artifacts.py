import asyncio
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from threading import Event
from time import monotonic

from app.agent.orchestrator import run_agent
from app.analysis.python_ast import CodeSymbol
from app.core.config import Settings
from app.core.scan_limits import ScanTimedOut, remaining_time
from app.llm.provider import AgentLLMProvider
from app.schemas.analysis import ProjectAnalysis
from app.schemas.architecture import ArchitectureGraph
from app.schemas.repository import RepositoryRequest, RepositoryScanResult
from app.services.architecture import architecture_graph
from app.services.python_analysis import PythonAnalysisService
from app.services.repository_checkout import repository_checkout, run_local
from app.services.source_links import visible_path
from app.tools.repository_reader import RepositoryReader

MAX_ARTIFACT_GRAPH_NODES = 24
MAX_ARTIFACT_GRAPH_EDGES = 32


@dataclass(frozen=True)
class RepositoryArtifact:
    scan: RepositoryScanResult
    analysis: ProjectAnalysis
    graph: ArchitectureGraph
    read_lines: Callable[[str], list[str]]
    symbols: list[CodeSymbol]


def artifact_scan(scan: RepositoryScanResult) -> RepositoryScanResult:
    files = [file for file in scan.files if visible_path(file.path)]
    allowed = {file.path for file in files}
    directories = {
        parent.as_posix()
        for path in allowed
        for parent in PurePosixPath(path).parents
        if parent != PurePosixPath(".")
    }
    languages = Counter(file.language for file in files if file.language is not None)
    return scan.model_copy(
        update={
            "files": files,
            "directories": sorted(directories),
            "file_count": len(files),
            "languages": dict(sorted(languages.items())),
            "readme_files": [path for path in scan.readme_files if path in allowed],
            "dependency_files": [
                path for path in scan.dependency_files if path in allowed
            ],
        }
    )


def render_checkout[T](
    root: Path,
    scan: RepositoryScanResult,
    analysis: ProjectAnalysis,
    deadline: float,
    cancel: Event,
    render: Callable[[RepositoryArtifact], T],
    include_symbols: bool,
) -> T:
    reader = RepositoryReader(root, scan)
    python = PythonAnalysisService(reader.files, reader.read_source, deadline)
    symbols: list[CodeSymbol] = []
    graph = architecture_graph(
        python,
        max_nodes=MAX_ARTIFACT_GRAPH_NODES,
        max_edges=MAX_ARTIFACT_GRAPH_EDGES,
        cancel=cancel,
        on_symbols=symbols.extend if include_symbols else None,
    )

    def read_lines(path: str) -> list[str]:
        if cancel.is_set():
            raise ScanTimedOut("Repository artifact generation cancelled")
        remaining_time(deadline)
        return reader.read_lines(path)

    result = render(RepositoryArtifact(scan, analysis, graph, read_lines, symbols))
    remaining_time(deadline)
    return result


async def generate_repository_artifact[T](
    request: RepositoryRequest,
    provider: AgentLLMProvider,
    settings: Settings,
    render: Callable[[RepositoryArtifact], T],
    *,
    include_symbols: bool = False,
) -> T:
    deadline = monotonic() + settings.agent_timeout_seconds
    cancel = Event()
    try:
        async with asyncio.timeout(remaining_time(deadline)):
            async with repository_checkout(request, settings, deadline) as (root, scan):
                scoped_scan = await run_local(partial(artifact_scan, scan))
                analysis = await run_agent(
                    root, scoped_scan, provider, settings, deadline
                )
                return await run_local(
                    partial(
                        render_checkout,
                        root,
                        scoped_scan,
                        analysis,
                        deadline,
                        cancel,
                        render,
                        include_symbols,
                    ),
                    cancel.set,
                )
    except TimeoutError:
        raise ScanTimedOut("Repository artifact generation timed out") from None
