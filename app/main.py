from collections.abc import Callable
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.health import router as health_router
from app.api.limits import RepositoryLimits
from app.api.repositories import create_repositories_router
from app.core.config import Settings
from app.llm.provider import AgentLLMProvider


def create_app(
    settings: Settings | None = None,
    *,
    provider_factory: Callable[[Settings], AgentLLMProvider] | None = None,
) -> FastAPI:
    settings = settings or Settings()
    application = FastAPI(title=settings.app_name)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        # Validation inputs can contain credentials in rejected repository URLs.
        details = [
            {key: item[key] for key in ("type", "loc", "msg")}
            for item in error.errors()
        ]
        return JSONResponse(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY, content={"detail": details}
        )

    application.add_middleware(
        RepositoryLimits,
        per_minute=settings.api_requests_per_minute,
        concurrent=settings.api_max_concurrent_operations,
    )
    application.include_router(health_router)
    application.include_router(
        create_repositories_router(settings, provider_factory=provider_factory)
    )
    return application


app = create_app()
