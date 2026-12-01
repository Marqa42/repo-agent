from app.core.config import Settings
from app.llm.provider import AgentLLMProvider
from app.presentations.expert import render_expert_presentation
from app.presentations.investor import render_investor_presentation
from app.presentations.powerpoint import render_pptx
from app.schemas.presentation import (
    ExpertPresentationResult,
    InvestorPresentationResult,
)
from app.schemas.repository import RepositoryRequest
from app.services.repository_artifacts import (
    RepositoryArtifact,
    generate_repository_artifact,
)


def render_investor(artifact: RepositoryArtifact) -> InvestorPresentationResult:
    return render_investor_presentation(
        artifact.scan, artifact.analysis, artifact.graph, artifact.read_lines
    )


def render_expert(artifact: RepositoryArtifact) -> ExpertPresentationResult:
    return render_expert_presentation(
        artifact.scan,
        artifact.analysis,
        artifact.graph,
        artifact.read_lines,
        artifact.symbols,
    )


def render_investor_pptx(artifact: RepositoryArtifact) -> bytes:
    result = render_investor(artifact)
    return render_pptx(
        result.repository,
        result.presentation.slides,
        label="Инвесторский обзор",
        graph=artifact.graph,
    )


def render_expert_pptx(artifact: RepositoryArtifact) -> bytes:
    result = render_expert(artifact)
    return render_pptx(
        result.repository,
        result.presentation.slides,
        label="Технический разбор",
        graph=artifact.graph,
    )


async def generate_investor_presentation(
    request: RepositoryRequest, provider: AgentLLMProvider, settings: Settings
) -> InvestorPresentationResult:
    return await generate_repository_artifact(
        request, provider, settings, render_investor
    )


async def generate_expert_presentation(
    request: RepositoryRequest, provider: AgentLLMProvider, settings: Settings
) -> ExpertPresentationResult:
    return await generate_repository_artifact(
        request, provider, settings, render_expert, include_symbols=True
    )


async def export_investor_pptx(
    request: RepositoryRequest, provider: AgentLLMProvider, settings: Settings
) -> bytes:
    return await generate_repository_artifact(
        request, provider, settings, render_investor_pptx
    )


async def export_expert_pptx(
    request: RepositoryRequest, provider: AgentLLMProvider, settings: Settings
) -> bytes:
    return await generate_repository_artifact(
        request, provider, settings, render_expert_pptx, include_symbols=True
    )
