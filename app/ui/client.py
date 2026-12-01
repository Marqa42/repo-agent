from enum import StrEnum
from time import monotonic
from urllib.parse import urlsplit

import httpx
from pydantic import Field, PositiveFloat, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas.architecture import RepositoryArchitectureResult
from app.schemas.documentation import RepositoryDocumentationResult
from app.schemas.presentation import (
    ExpertPresentationResult,
    InvestorPresentationResult,
)
from app.schemas.repository import RepositoryRequest, RepositoryScanResult

PPTX_TYPE = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
PPTX_LIMIT = 1024 * 1024
MARKDOWN_LIMIT = 64 * 1024


class UISettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="REPOAGENT_UI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )
    api_url: str = "http://127.0.0.1:8000"
    api_timeout_seconds: PositiveFloat = Field(default=120, allow_inf_nan=False)

    @field_validator("api_url")
    @classmethod
    def validate_api_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or parts.path not in {"", "/"}
            or parts.query
            or parts.fragment
            or any(char.isspace() or char == "\\" for char in value)
        ):
            raise ValueError("Expected an HTTP(S) API origin")
        # Accessing port validates malformed or out-of-range values.
        if parts.port == 0:
            raise ValueError("Invalid API port")
        return f"{parts.scheme}://{parts.netloc}"


class Operation(StrEnum):
    SCAN = "scan"
    ARCHITECTURE = "architecture"
    DOCUMENTATION = "documentation"
    INVESTOR = "presentations/investor"
    EXPERT = "presentations/expert"


type Result = (
    RepositoryScanResult
    | RepositoryArchitectureResult
    | RepositoryDocumentationResult
    | InvestorPresentationResult
    | ExpertPresentationResult
)

RESPONSES = {
    Operation.SCAN: (RepositoryScanResult, 4 * 1024 * 1024),
    Operation.ARCHITECTURE: (RepositoryArchitectureResult, 4 * 1024 * 1024),
    Operation.DOCUMENTATION: (RepositoryDocumentationResult, 512 * 1024),
    Operation.INVESTOR: (InvestorPresentationResult, 64 * 1024),
    Operation.EXPERT: (ExpertPresentationResult, 64 * 1024),
}
STATUS_ERRORS = {
    413: "Репозиторий или результат превышает лимит API.",
    422: "Укажите HTTPS-ссылку на публичный репозиторий GitHub.",
    429: "API временно ограничил число запросов. Попробуйте позже.",
    502: "API не смог получить репозиторий или ответ сервиса анализа.",
    503: "Сервис недоступен. Для генерации проверьте ключ OpenAI на сервере API.",
    504: "API превысил время анализа. Попробуйте меньший репозиторий.",
}


class APIError(Exception):
    pass


class APIClient:
    def __init__(
        self, settings: UISettings, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.settings = settings
        self.transport = transport

    def result(self, operation: Operation, url: str) -> Result:
        schema, limit = RESPONSES[operation]
        content = self.request(operation.value, url, "application/json", limit)
        try:
            result = schema.model_validate_json(content)
        except ValidationError:
            raise APIError("API вернул ответ в неожиданном формате.") from None
        if (
            isinstance(result, RepositoryDocumentationResult)
            and len(result.markdown.encode("utf-8")) > MARKDOWN_LIMIT
        ):
            raise APIError("Markdown-документ превышает лимит размера.")
        return result

    def pptx(self, operation: Operation, url: str) -> bytes:
        if operation not in {Operation.INVESTOR, Operation.EXPERT}:
            raise APIError("Экспорт PPTX доступен для презентаций.")
        content = self.request(f"{operation.value}/pptx", url, PPTX_TYPE, PPTX_LIMIT)
        if not content.startswith(b"PK\x03\x04"):
            raise APIError("API вернул файл в неожиданном формате.")
        return content

    def request(self, route: str, url: str, media_type: str, limit: int) -> bytes:
        try:
            repository = RepositoryRequest(url=url.strip())
        except ValidationError:
            raise APIError(STATUS_ERRORS[422]) from None

        window = self.settings.api_timeout_seconds
        deadline = monotonic() + window
        try:
            with (
                httpx.Client(
                    base_url=self.settings.api_url,
                    timeout=httpx.Timeout(window, connect=min(5.0, window)),
                    follow_redirects=False,
                    trust_env=False,
                    transport=self.transport,
                ) as client,
                client.stream(
                    "POST",
                    f"/api/v1/repositories/{route}",
                    json=repository.model_dump(),
                    headers={"Accept": media_type, "Accept-Encoding": "identity"},
                ) as response,
            ):
                if response.status_code != 200:
                    raise APIError(
                        STATUS_ERRORS.get(
                            response.status_code, "API не выполнил запрос."
                        )
                    )
                content_type = response.headers.get("content-type", "").split(";", 1)[0]
                encoding = response.headers.get("content-encoding", "identity")
                if (
                    content_type.strip().lower() != media_type
                    or encoding.lower() != "identity"
                ):
                    raise APIError("API вернул неподдерживаемый формат ответа.")
                size = response.headers.get("content-length")
                if size is not None:
                    try:
                        declared_size = int(size)
                    except ValueError:
                        raise APIError(
                            "API вернул некорректный размер ответа."
                        ) from None
                    if declared_size < 0 or declared_size > limit:
                        raise APIError("Ответ API превышает лимит размера.")
                data = bytearray()
                # MockTransport and other buffered transports may pre-read the body.
                chunks = (
                    [response.content]
                    if response.is_stream_consumed
                    else response.iter_raw()
                )
                for chunk in chunks:
                    if monotonic() > deadline:
                        raise APIError("Время ожидания ответа API истекло.")
                    if len(data) + len(chunk) > limit:
                        raise APIError("Ответ API превышает лимит размера.")
                    data.extend(chunk)
                return bytes(data)
        except httpx.TimeoutException:
            raise APIError("Время ожидания ответа API истекло.") from None
        except httpx.RequestError:
            raise APIError(
                "Не удалось подключиться к API или получить ответ."
            ) from None
