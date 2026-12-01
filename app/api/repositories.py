import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from http import HTTPStatus

from fastapi import APIRouter, HTTPException, Request, Response

from app.agent.orchestrator import AgentLimitExceeded, analyze_with_agent
from app.core.config import Settings
from app.core.scan_limits import ScanLimitExceeded, ScanTimedOut
from app.documentation.service import generate_documentation
from app.llm.errors import LLMError, LLMErrorKind
from app.llm.openai_provider import OpenAIProvider
from app.llm.provider import AgentLLMProvider
from app.presentations.powerpoint import PPTX_MEDIA_TYPE
from app.presentations.service import (
    export_expert_pptx,
    export_investor_pptx,
    generate_expert_presentation,
    generate_investor_presentation,
)
from app.schemas.analysis import RepositoryAnalysisResult
from app.schemas.architecture import RepositoryArchitectureResult
from app.schemas.documentation import RepositoryDocumentationResult
from app.schemas.presentation import (
    ExpertPresentationResult,
    InvestorPresentationResult,
)
from app.schemas.repository import RepositoryRequest, RepositoryScanResult
from app.services.architecture import analyze_architecture
from app.services.repository_analysis import analyze_repository
from app.services.repository_checkout import run_local
from app.services.repository_scan import scan_repository
from app.tools.git_repository import RepositoryUnavailable

LLM_HTTP_STATUS = {
    LLMErrorKind.NOT_CONFIGURED: HTTPStatus.SERVICE_UNAVAILABLE,
    LLMErrorKind.AUTHORIZATION: HTTPStatus.BAD_GATEWAY,
    LLMErrorKind.TIMEOUT: HTTPStatus.GATEWAY_TIMEOUT,
    LLMErrorKind.RATE_LIMIT: HTTPStatus.SERVICE_UNAVAILABLE,
    LLMErrorKind.UNAVAILABLE: HTTPStatus.BAD_GATEWAY,
    LLMErrorKind.INVALID_RESPONSE: HTTPStatus.BAD_GATEWAY,
}


PPTX_RESPONSES = {
    200: {
        "content": {PPTX_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}}}
    }
}


def pptx_response(content: bytes, filename: str) -> Response:
    return Response(
        content=content,
        media_type=PPTX_MEDIA_TYPE,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def get_llm_provider(settings: Settings) -> AgentLLMProvider:
    key = settings.openai_api_key
    if key is None or not key.get_secret_value().strip():
        raise LLMError(LLMErrorKind.NOT_CONFIGURED)
    return OpenAIProvider(
        api_key=key,
        model=settings.llm_model,
        timeout=settings.llm_timeout,
        max_output_tokens=settings.llm_max_output_tokens,
        max_retries=settings.llm_max_retries,
    )


@contextmanager
def repository_errors() -> Iterator[None]:
    try:
        yield
    except ScanLimitExceeded as error:
        raise HTTPException(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(error)) from error
    except ScanTimedOut as error:
        raise HTTPException(HTTPStatus.GATEWAY_TIMEOUT, str(error)) from error
    except RepositoryUnavailable as error:
        raise HTTPException(HTTPStatus.BAD_GATEWAY, str(error)) from error
    except OSError as error:
        raise HTTPException(
            HTTPStatus.INTERNAL_SERVER_ERROR, "Could not scan the repository"
        ) from error
    except AgentLimitExceeded as error:
        raise HTTPException(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(error)) from None
    except LLMError as error:
        raise HTTPException(LLM_HTTP_STATUS[error.kind], str(error)) from None


def scan_or_raise(
    request: RepositoryRequest, settings: Settings
) -> RepositoryScanResult:
    with repository_errors():
        return scan_repository(request, settings)


async def wait_for_disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def until_disconnect[T](http_request: Request, work: asyncio.Task[T]) -> T:
    disconnected = asyncio.create_task(wait_for_disconnect(http_request))
    try:
        done, _ = await asyncio.wait(
            {work, disconnected}, return_when=asyncio.FIRST_COMPLETED
        )
        if work in done:
            return work.result()
        disconnected.result()
        raise HTTPException(499, "Client disconnected")
    finally:
        if not work.done():
            work.cancel()
        disconnected.cancel()
        await asyncio.gather(work, disconnected, return_exceptions=True)


def create_repositories_router(
    settings: Settings,
    *,
    provider_factory: Callable[[Settings], AgentLLMProvider] | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/repositories", tags=["repositories"])

    @router.post("/scan")
    async def scan(request: RepositoryRequest) -> RepositoryScanResult:
        return await run_local(partial(scan_or_raise, request, settings))

    @router.post("/analyze", response_model_exclude_unset=True)
    async def analyze(request: RepositoryRequest) -> RepositoryAnalysisResult:
        with repository_errors():
            provider = (provider_factory or get_llm_provider)(settings)
            result = await run_local(partial(scan_or_raise, request, settings))
            return await analyze_repository(result, provider)

    @router.post("/agent/analyze")
    async def agent_analyze(
        request: RepositoryRequest, http_request: Request
    ) -> RepositoryAnalysisResult:
        with repository_errors():
            provider = (provider_factory or get_llm_provider)(settings)
            work = asyncio.create_task(analyze_with_agent(request, provider, settings))
            return await until_disconnect(http_request, work)

    @router.post("/architecture")
    async def architecture(
        request: RepositoryRequest, http_request: Request
    ) -> RepositoryArchitectureResult:
        with repository_errors():
            work = asyncio.create_task(analyze_architecture(request, settings))
            return await until_disconnect(http_request, work)

    @router.post("/documentation")
    async def documentation(
        request: RepositoryRequest, http_request: Request
    ) -> RepositoryDocumentationResult:
        with repository_errors():
            provider = (provider_factory or get_llm_provider)(settings)
            work = asyncio.create_task(
                generate_documentation(request, provider, settings)
            )
            return await until_disconnect(http_request, work)

    @router.post("/presentations/investor")
    async def investor_presentation(
        request: RepositoryRequest, http_request: Request
    ) -> InvestorPresentationResult:
        with repository_errors():
            provider = (provider_factory or get_llm_provider)(settings)
            work = asyncio.create_task(
                generate_investor_presentation(request, provider, settings)
            )
            return await until_disconnect(http_request, work)

    @router.post("/presentations/expert")
    async def expert_presentation(
        request: RepositoryRequest, http_request: Request
    ) -> ExpertPresentationResult:
        with repository_errors():
            provider = (provider_factory or get_llm_provider)(settings)
            work = asyncio.create_task(
                generate_expert_presentation(request, provider, settings)
            )
            return await until_disconnect(http_request, work)

    @router.post(
        "/presentations/investor/pptx",
        response_class=Response,
        responses=PPTX_RESPONSES,
    )
    async def investor_pptx(
        request: RepositoryRequest, http_request: Request
    ) -> Response:
        with repository_errors():
            provider = (provider_factory or get_llm_provider)(settings)
            work = asyncio.create_task(
                export_investor_pptx(request, provider, settings)
            )
            return pptx_response(
                await until_disconnect(http_request, work), "investor.pptx"
            )

    @router.post(
        "/presentations/expert/pptx", response_class=Response, responses=PPTX_RESPONSES
    )
    async def expert_pptx(
        request: RepositoryRequest, http_request: Request
    ) -> Response:
        with repository_errors():
            provider = (provider_factory or get_llm_provider)(settings)
            work = asyncio.create_task(export_expert_pptx(request, provider, settings))
            return pptx_response(
                await until_disconnect(http_request, work), "expert.pptx"
            )

    return router
