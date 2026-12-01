import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from app.schemas.repository import RepositoryInfo
from app.ui import client
from app.ui.client import PPTX_TYPE, APIClient, APIError, Operation, UISettings
from app.ui.safety import github_link, safe_markdown

URL = "https://github.com/example/project"
REPOSITORY = {
    "url": f"{URL}.git",
    "name": "project",
    "owner": "example",
    "commit_hash": "a" * 40,
}
SCAN = {
    "repository": REPOSITORY,
    "files": [{"path": "app.py", "language": "Python", "size_bytes": 12}],
    "directories": [],
    "file_count": 1,
    "languages": {"Python": 1},
    "readme_files": [],
    "dependency_files": [],
}
PRESENTATION = {
    "repository": REPOSITORY,
    "presentation": {
        "slides": [
            {
                "title": "Обзор",
                "kind": "overview",
                "bullets": [{"status": "fact", "text": "Статическое наблюдение."}],
            }
        ],
    },
    "markdown_preview": "## Обзор",
    "warnings": [],
}


def test_successful_response_validated_and_sent_only_to_configured_api() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://api.example.test/api/v1/repositories/scan"
        assert json.loads(request.content) == {"url": f"{URL}.git"}
        assert "authorization" not in request.headers
        return httpx.Response(200, json=SCAN)

    result = APIClient(
        UISettings(_env_file=None, api_url="https://api.example.test"),
        transport=httpx.MockTransport(handler),
    ).result(Operation.SCAN, f" {URL} ")
    assert result.repository.name == "project"


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (413, "лимит"),
        (503, "Сервис недоступен"),
        (504, "время анализа"),
    ],
)
def test_api_errors_do_not_expose_raw_details(status: int, message: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"detail": "synthetic-sensitive-message"})

    api = APIClient(UISettings(), transport=httpx.MockTransport(handler))
    with pytest.raises(APIError, match=message) as caught:
        api.result(Operation.DOCUMENTATION, URL)
    assert "synthetic-sensitive-message" not in str(caught.value)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (httpx.ConnectError, "подключиться"),
        (httpx.ReadTimeout, "Время ожидания"),
    ],
)
def test_connection_errors_are_readable(
    error: type[httpx.RequestError],
    message: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error("raw transport info", request=request)

    with pytest.raises(APIError, match=message):
        APIClient(UISettings(), transport=httpx.MockTransport(handler)).result(
            Operation.SCAN, URL
        )


@pytest.mark.parametrize(
    "origin",
    [
        "https://user:password@api.example.test",
        "file:///tmp/api",
        "https://api.example.test/path",
        "https://api.example.test?token=x",
    ],
)
def test_invalid_api_origins_rejected(origin: str) -> None:
    with pytest.raises(ValidationError):
        UISettings(_env_file=None, api_url=origin)


def test_bad_repository_url_never_reaches_the_api() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid GitHub URL reached the backend")

    with pytest.raises(APIError, match="HTTPS"):
        APIClient(UISettings(), transport=httpx.MockTransport(handler)).result(
            Operation.SCAN, "https://other.example/project"
        )


@pytest.mark.parametrize("operation", [Operation.INVESTOR, Operation.EXPERT])
def test_pptx_download_validates_type_route_and_size(operation: Operation) -> None:
    payload = b"PK\x03\x04sample-pptx"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/api/v1/repositories/{operation.value}/pptx"
        return httpx.Response(200, content=payload, headers={"Content-Type": PPTX_TYPE})

    api = APIClient(UISettings(), transport=httpx.MockTransport(handler))
    assert api.pptx(operation, URL) == payload


def test_streaming_bound_applies_without_content_length() -> None:
    class LargeStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b"PK\x03\x04" + b"x" * (1024 * 1024)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, stream=LargeStream(), headers={"Content-Type": PPTX_TYPE}
        )

    api = APIClient(UISettings(), transport=httpx.MockTransport(handler))
    with pytest.raises(APIError, match="лимит размера"):
        api.pptx(Operation.INVESTOR, URL)


def test_content_type_and_redirect_are_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "127.0.0.1"
        return httpx.Response(302, headers={"Location": "https://other.example/"})

    with pytest.raises(APIError):
        APIClient(
            UISettings(_env_file=None), transport=httpx.MockTransport(handler)
        ).result(Operation.SCAN, URL)
    api = APIClient(
        UISettings(),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, text="not JSON")
        ),
    )
    with pytest.raises(APIError, match="формат"):
        api.result(Operation.SCAN, URL)


def test_markdown_does_not_activate_html_external_images_or_mermaid() -> None:
    repo = RepositoryInfo.model_validate(REPOSITORY)
    allowed = github_link(repo, "src/file.py", 1, 2)
    assert allowed is not None
    value = (
        "# Заголовок\n\n"
        f"Тезис **факт** и [код]({allowed}).\n\n"
        "![img](https://remote.example/pixel) [внешний](https://remote.example/)\n\n"
        "<script>alert(123)</script>\n\n"
        "OPENAI_API_KEY=synthetic-fixture\n\n"
        '```mermaid\nflowchart TD\nclick A "https://remote.example/"\n```'
    )
    result = safe_markdown(value, {allowed})
    assert "# Заголовок" in result
    assert "Тезис **факт** и " in result
    assert f"[код]({allowed})" in result
    assert "![" not in result and "](https://remote.example" not in result
    assert "<script>" not in result
    assert "synthetic-fixture" not in result
    assert "```mermaid" not in result and "    flowchart TD" in result
    assert github_link(repo, "../outside.py", 1, 1) is None
    assert github_link(repo, "main.py", 2, 1) is None


def test_streamlit_rerun_reuses_result_and_prepared_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        relative = request.url.path.rsplit("/repositories/", 1)[1]
        calls.append(relative)
        if relative.endswith("/pptx"):
            return httpx.Response(
                200, content=b"PK\x03\x04fixture", headers={"Content-Type": PPTX_TYPE}
            )
        return httpx.Response(200, json=PRESENTATION)

    monkeypatch.setattr(
        client,
        "APIClient",
        lambda settings: APIClient(settings, transport=httpx.MockTransport(handler)),
    )
    ui = AppTest.from_file(Path(__file__).resolve().parents[1] / "app/ui/main.py").run()
    assert not ui.exception and calls == []
    ui.text_input[0].set_value(URL)
    ui.selectbox[0].set_value(Operation.INVESTOR)
    ui.button[0].click().run()
    assert not ui.exception and calls == ["presentations/investor"]
    assert ui.header[0].value == "example&#47;project"

    ui.run()
    assert not ui.exception and calls == ["presentations/investor"]
    next(
        button for button in ui.button if button.label == "Подготовить PPTX"
    ).click().run()
    assert not ui.exception and calls == [
        "presentations/investor",
        "presentations/investor/pptx",
    ]
    assert ui.session_state["pptx"].startswith(b"PK")
    ui.run()
    assert not ui.exception and len(calls) == 2


def test_streamlit_graph_uses_typed_nodes_instead_of_mermaid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "repository": REPOSITORY,
        "graph": {
            "nodes": [{"path": "app.py"}],
            "edges": [],
            "groups": [],
            "unresolved_imports": [],
            "warnings": [],
            "partial": False,
        },
        "mermaid": {
            "code": "click A https://remote.example",
            "omitted_nodes": 0,
            "omitted_edges": 0,
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/architecture")
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(
        client,
        "APIClient",
        lambda settings: APIClient(settings, transport=httpx.MockTransport(handler)),
    )
    ui = AppTest.from_file(Path(__file__).resolve().parents[1] / "app/ui/main.py").run()
    ui.text_input[0].set_value(URL)
    ui.selectbox[0].set_value(Operation.ARCHITECTURE)
    ui.button[0].click().run()
    assert not ui.exception
    charts = ui.get("graphviz_chart")
    assert len(charts) == 1
    chart = str(charts[0].proto)
    assert "app.py" in chart and "remote.example" not in chart
