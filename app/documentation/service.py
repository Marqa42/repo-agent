from collections.abc import Callable

from app.analysis.architecture import render_mermaid
from app.core.config import Settings
from app.documentation.markdown import render_documentation
from app.llm.provider import AgentLLMProvider
from app.schemas.analysis import ProjectAnalysis
from app.schemas.architecture import ArchitectureGraph
from app.schemas.documentation import RepositoryDocumentationResult
from app.schemas.repository import RepositoryRequest, RepositoryScanResult
from app.services.repository_artifacts import generate_repository_artifact


def render(
    scan: RepositoryScanResult,
    analysis: ProjectAnalysis,
    graph: ArchitectureGraph,
    read_lines: Callable[[str], list[str]],
) -> RepositoryDocumentationResult:
    return render_documentation(
        scan, analysis, graph, render_mermaid(graph), read_lines
    )


async def generate_documentation(
    request: RepositoryRequest, provider: AgentLLMProvider, settings: Settings
) -> RepositoryDocumentationResult:
    return await generate_repository_artifact(request, provider, settings, render)
