import asyncio
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path, PurePosixPath
from threading import Event
from time import monotonic

from app.analysis.architecture import build_graph, render_mermaid
from app.analysis.python_ast import CodeSymbol, PythonFileAnalysis
from app.core.config import Settings
from app.core.scan_limits import ScanTimedOut, remaining_time
from app.schemas.architecture import (
    ArchitectureGraph,
    ArchitectureNode,
    RepositoryArchitectureResult,
)
from app.schemas.repository import RepositoryRequest, RepositoryScanResult
from app.services.python_analysis import PythonAnalysisService
from app.services.repository_checkout import repository_checkout, run_local
from app.tools.repository_reader import SECRET, RepositoryReader

MAX_GRAPH_NODES = 128
MAX_GRAPH_EDGES = 512
MAX_UNRESOLVED_IMPORTS = 128


def architecture_graph(
    python: PythonAnalysisService,
    *,
    max_nodes: int = MAX_GRAPH_NODES,
    max_edges: int = MAX_GRAPH_EDGES,
    max_unresolved: int = MAX_UNRESOLVED_IMPORTS,
    cancel: Event | None = None,
    on_symbols: Callable[[list[CodeSymbol]], None] | None = None,
) -> ArchitectureGraph:
    modules = python.module_index()
    nodes: list[ArchitectureNode] = []
    package_names: dict[str, str] = {}
    for path in python.paths[:max_nodes]:
        module = modules.by_path.get(path)
        file_path = PurePosixPath(path)
        package = str(file_path.parent / "__init__.py")
        package_module = modules.by_path.get(package)
        if package_module is not None:
            package_names[package] = package_module
        nodes.append(
            ArchitectureNode(
                path=path,
                module=module,
                package_path=package if package_module else None,
            )
        )

    def analyses() -> Iterator[PythonFileAnalysis]:
        for node in nodes:
            if cancel is not None and cancel.is_set():
                raise ScanTimedOut("Architecture analysis cancelled")
            result = python.analyze_file(node.path)
            # AST can normalize identifiers after the reader's source inspection.
            if SECRET.search(result.model_dump_json()):
                result.imports.clear()
                result.note(
                    "filtered", "Some metadata was withheld by the content filter"
                )
            elif on_symbols is not None:
                on_symbols(result.symbols)
            yield result

    graph = build_graph(
        nodes,
        package_names,
        analyses(),
        omitted_nodes=len(python.paths) - len(nodes),
        max_edges=max_edges,
        max_unresolved=max_unresolved,
    )
    remaining_time(python.deadline)
    return graph


async def analyze_architecture(
    request: RepositoryRequest, settings: Settings
) -> RepositoryArchitectureResult:
    deadline = monotonic() + settings.scan_timeout_seconds
    cancelled = Event()

    def generate(
        root: Path, scan: RepositoryScanResult
    ) -> RepositoryArchitectureResult:
        reader = RepositoryReader(root, scan)
        python = PythonAnalysisService(reader.files, reader.read_source, deadline)
        graph = architecture_graph(python, cancel=cancelled)
        return RepositoryArchitectureResult(
            repository=scan.repository, graph=graph, mermaid=render_mermaid(graph)
        )

    try:
        async with asyncio.timeout(remaining_time(deadline)):
            async with repository_checkout(request, settings, deadline) as (root, scan):
                return await run_local(partial(generate, root, scan), cancelled.set)
    except TimeoutError:
        raise ScanTimedOut("Architecture analysis timed out") from None
