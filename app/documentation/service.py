from app.analysis.architecture import render_mermaid
from app.core.config import Settings
from app.documentation.markdown import render_documentation
from app.llm.provider import AgentLLMProvider
from app.schemas.documentation import RepositoryDocumentationResult
from app.schemas.repository import RepositoryRequest
from app.services.repository_artifacts import (
    RepositoryArtifact,
    generate_repository_artifact,
)


def render(artifact: RepositoryArtifact) -> RepositoryDocumentationResult:
    return render_documentation(
        artifact.scan,
        artifact.analysis,
        artifact.graph,
        render_mermaid(artifact.graph),
        artifact.read_lines,
    )


async def generate_documentation(
    request: RepositoryRequest, provider: AgentLLMProvider, settings: Settings
) -> RepositoryDocumentationResult:
    return await generate_repository_artifact(request, provider, settings, render)
