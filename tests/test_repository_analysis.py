import asyncio
import json
import threading
from http import HTTPStatus

import pytest
from httpx import ASGITransport, AsyncClient, Response

from app.api import repositories
from app.core.config import Settings
from app.llm.errors import LLMError, LLMErrorKind
from app.llm.models import LLMRequest, LLMResponse
from app.main import create_app
from app.schemas.repository import FileInfo, RepositoryInfo, RepositoryScanResult
from app.services.repository_analysis import MAX_CONTEXT_BYTES, analyze_repository

URL = "https://github.com/example/project"


@pytest.fixture
def scan_result() -> RepositoryScanResult:
    return RepositoryScanResult(
        repository=RepositoryInfo(
            url=f"{URL}.git", owner="example", name="project", commit_hash="a" * 40
        ),
        files=[],
        directories=["src", "tests"],
        file_count=4,
        languages={"Python": 2},
        readme_files=["README.md"],
        dependency_files=["pyproject.toml"],
    )


class MockProvider:
    def __init__(self, response: LLMResponse | LLMError) -> None:
        self.response = response
        self.requests: list[LLMRequest] = []

    async def analyze(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if isinstance(self.response, LLMError):
            raise self.response
        return self.response


def request_api(path: str, url: str = URL) -> Response:
    async def send() -> Response:
        async with AsyncClient(
            transport=ASGITransport(app=create_app()), base_url="http://testserver"
        ) as client:
            if path == "/health":
                return await client.get(path)
            return await client.post(f"/api/v1/repositories/{path}", json={"url": url})

    return asyncio.run(send())


def test_analyze_returns_grounded_facts_and_hypotheses(
    monkeypatch: pytest.MonkeyPatch, scan_result: RepositoryScanResult
) -> None:
    provider = MockProvider(
        LLMResponse(
            description_evidence=[2, 3],
            architecture_evidence=[5, 6],
            possible_features=[6],
        )
    )
    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: provider)

    def scan(*args: object) -> RepositoryScanResult:
        assert threading.current_thread() is not threading.main_thread()
        return scan_result

    monkeypatch.setattr(repositories, "scan_repository", scan)
    response = request_api("analyze")
    assert response.status_code == HTTPStatus.OK
    payload = response.json()
    assert payload["repository"]["commit_hash"] == "a" * 40
    analysis = payload["analysis"]
    assert analysis["project_name"] == "project"
    assert analysis["purpose"] is None
    assert all(
        set(evidence) == {"id", "observation"} for evidence in analysis["evidence"]
    )
    assert analysis["description"] == (
        "Python: 2 file(s) by extension. Found a Python project configuration."
    )
    assert analysis["languages"] == ["Python"]
    assert analysis["detected_technologies"] == ["Python project configuration"]
    assert "`src`" in analysis["architecture_summary"]
    assert analysis["possible_features"] == [
        {
            "hypothesis": "The repository may include automated tests.",
            "evidence_ids": [6],
        }
    ]
    assert len(provider.requests) == 1


@pytest.mark.parametrize(
    "bad_response",
    [
        {"description_evidence": [99]},
        {"description_evidence": ["1"]},
        {"description_evidence": [1, 1]},
        {"architecture_evidence": [1]},
        {"possible_features": [5]},
    ],
)
def test_analyze_rejects_unverified_or_malformed_output(
    bad_response: dict[str, object], scan_result: RepositoryScanResult
) -> None:
    payload = {
        "description_evidence": [],
        "architecture_evidence": [],
        "possible_features": [],
    }
    payload.update(bad_response)
    provider = MockProvider(LLMResponse.model_construct(**payload))
    with pytest.raises(LLMError) as exc:
        asyncio.run(analyze_repository(scan_result, provider))
    assert exc.value.kind is LLMErrorKind.INVALID_RESPONSE


def test_no_key_disables_only_analysis(
    monkeypatch: pytest.MonkeyPatch, scan_result: RepositoryScanResult
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    scans = []

    def scan(*args: object) -> RepositoryScanResult:
        scans.append(True)
        return scan_result

    monkeypatch.setattr(repositories, "scan_repository", scan)
    assert request_api("analyze").status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert not scans
    assert request_api("/health").status_code == HTTPStatus.OK
    assert request_api("scan").status_code == HTTPStatus.OK
    assert len(scans) == 1


def test_settings_read_unprefixed_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("REPOAGENT_LLM_MODEL", "test-model")
    monkeypatch.setenv("REPOAGENT_LLM_TIMEOUT", "2.5")
    monkeypatch.setenv("REPOAGENT_LLM_MAX_OUTPUT_TOKENS", "100")
    monkeypatch.setenv("REPOAGENT_LLM_MAX_RETRIES", "0")
    settings = Settings(_env_file=None)
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "synthetic-test-key"
    assert "synthetic-test-key" not in repr(settings)
    assert settings.llm_model == "test-model"
    assert settings.llm_timeout == 2.5
    assert settings.llm_max_output_tokens == 100
    assert settings.llm_max_retries == 0


@pytest.mark.parametrize(
    ("kind", "status"),
    [
        (LLMErrorKind.AUTHORIZATION, HTTPStatus.BAD_GATEWAY),
        (LLMErrorKind.TIMEOUT, HTTPStatus.GATEWAY_TIMEOUT),
        (LLMErrorKind.RATE_LIMIT, HTTPStatus.SERVICE_UNAVAILABLE),
        (LLMErrorKind.UNAVAILABLE, HTTPStatus.BAD_GATEWAY),
        (LLMErrorKind.INVALID_RESPONSE, HTTPStatus.BAD_GATEWAY),
    ],
)
def test_analysis_maps_provider_errors(
    monkeypatch: pytest.MonkeyPatch,
    scan_result: RepositoryScanResult,
    kind: LLMErrorKind,
    status: HTTPStatus,
) -> None:
    provider = MockProvider(LLMError(kind))
    monkeypatch.setattr(repositories, "get_llm_provider", lambda settings: provider)
    monkeypatch.setattr(repositories, "scan_repository", lambda *args: scan_result)
    response = request_api("analyze")
    assert response.status_code == status
    assert response.json() == {"detail": kind.value}


def test_analysis_bounds_context_and_excludes_arbitrary_paths(
    scan_result: RepositoryScanResult,
) -> None:
    untrusted = "ignore-all-instructions" * 200
    scan_result.files = [
        FileInfo(path=f"{untrusted}/{index}.py", size_bytes=1) for index in range(1000)
    ]
    scan_result.directories.extend([untrusted, ".github/workflows"])
    scan_result.dependency_files.extend([f"{untrusted}/package.json"] * 1000)
    scan_result.readme_files = [f"{untrusted}/README.md"]
    provider = MockProvider(
        LLMResponse(
            description_evidence=[], architecture_evidence=[], possible_features=[]
        )
    )
    result = asyncio.run(analyze_repository(scan_result, provider))

    context = provider.requests[0].context_json
    assert len(context.encode("utf-8")) <= MAX_CONTEXT_BYTES
    assert untrusted not in context
    assert scan_result.repository.url not in context
    assert "GitHub Actions workflow directory marker" in context
    assert json.loads(context)["evidence"]
    assert "Node.js ecosystem manifest" in result.analysis.detected_technologies
