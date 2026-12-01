from app.core.config import Settings
from app.llm.provider import AgentLLMProvider
from app.presentations.investor import render_investor_presentation
from app.schemas.presentation import InvestorPresentationResult
from app.schemas.repository import RepositoryRequest
from app.services.repository_artifacts import generate_repository_artifact


async def generate_investor_presentation(
    request: RepositoryRequest, provider: AgentLLMProvider, settings: Settings
) -> InvestorPresentationResult:
    return await generate_repository_artifact(
        request, provider, settings, render_investor_presentation
    )
