import asyncio
import sys
from collections.abc import Iterator
from http import HTTPStatus
from pathlib import Path
from time import monotonic

import pytest
from git import Git, Repo
from httpx import ASGITransport, AsyncClient, Response
from pydantic import ValidationError

from app.core.config import Settings
from app.core.scan_limits import ScanLimitExceeded, ScanTimedOut
from app.main import create_app
from app.schemas.repository import RepositoryRequest
from app.services.repository_scan import scan_repository, scan_worktree
from app.tools import git_repository
from app.tools.git_repository import RepositoryUnavailable

URL = "https://github.com/example/project"


@pytest.mark.parametrize("url", [URL, f"{URL}.git", f"{URL}/", f"{URL}.git/"])
def test_repository_url_is_normalized(url: str) -> None:
    assert RepositoryRequest(url=url).url == f"{URL}.git"


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/example/project",
        "https://github.com.evil.org/example/project",
        "https://github.com@evil.org/example/project",
        "https://token@github.com/example/project",
        "https://github.com:443/example/project",
        "https://github.com/example/project/issues",
        "https://github.com/example/..",
        "https://github.com/example/%2e%2e",
        f"{URL}?token=test",
        f"{URL}#readme",
        f"{URL}\n",
        "git@github.com:example/project.git",
    ],
)
def test_invalid_repository_url_is_rejected(url: str) -> None:
    with pytest.raises(ValidationError):
        RepositoryRequest(url=url)


def test_worktree_filters_files_and_lists_relative_paths(tmp_path: Path) -> None:
    root = tmp_path / "repository"
    root.mkdir()
    for path, content in {
        "README.md": b"# Example\n",
        "src/main.PY": b"print(1)\n",
        "src/client.ts": b"export {}\n",
        "requirements-dev.txt": b"pytest\n",
        "package.json": b"{}\n",
        ".env.local": b"SECRET=example\n",
        "cert.pem": b"private material\n",
        "id_ed25519": b"private material\n",
        "node_modules/nested/lib.js": b"export {}\n",
        ".git/config": b"text\n",
        "blob.txt": b"abc\x00def",
        "fake.png": b"plain text\n",
    }.items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
    outside = tmp_path / "outside.py"
    outside.write_text("outside\n", encoding="utf-8")
    (root / "link.py").symlink_to(outside)
    (root / "linked-dir").symlink_to(tmp_path, target_is_directory=True)
    (root / "dangling").symlink_to(tmp_path / "missing")

    files, directories = scan_worktree(root, 10, monotonic() + 5)

    assert directories == ["src"]
    assert [file.path for file in files] == [
        "README.md",
        "package.json",
        "requirements-dev.txt",
        "src/client.ts",
        "src/main.PY",
    ]
    assert files[-1].size_bytes == 9
    assert files[-1].language == "Python"
    with pytest.raises(ScanLimitExceeded):
        scan_worktree(root, 5, monotonic() + 5)


@pytest.fixture
def local_clone(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Path]]:
    roots: list[Path] = []

    def clone(url: str, root: Path, max_bytes: int, deadline: float) -> None:
        assert url == f"{URL}.git"
        roots.append(root)
        with Repo.init(root) as repo:
            (root / "README.md").write_text("# Example\n", encoding="utf-8")
            (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
            (root / "main.py").write_text("print(1)\n", encoding="utf-8")
            with repo.config_writer() as config:
                config.set_value("user", "name", "Test")
                config.set_value("user", "email", "test@example.invalid")
            repo.index.add(["README.md", "pyproject.toml", "main.py"])
            repo.index.commit("Fixture")

    monkeypatch.setattr(git_repository, "clone_repository", clone)
    yield roots
    assert roots
    assert all(not root.parent.exists() for root in roots)


def test_scan_collects_metadata_and_cleans_up(local_clone: list[Path]) -> None:
    result = scan_repository(RepositoryRequest(url=URL), Settings())
    assert len(result.repository.commit_hash) == 40
    assert result.repository.name == "project"
    assert result.languages == {"Python": 1}
    assert result.readme_files == ["README.md"]
    assert result.dependency_files == ["pyproject.toml"]
    assert result.file_count == 3
    assert not local_clone[0].parent.exists()


def test_scan_cleans_up_after_file_limit(local_clone: list[Path]) -> None:
    with pytest.raises(ScanLimitExceeded):
        scan_repository(RepositoryRequest(url=URL), Settings(scan_max_files=1))
    assert not local_clone[0].parent.exists()


@pytest.mark.parametrize(
    ("script", "error"),
    [
        ("raise SystemExit(1)", RepositoryUnavailable),
        ("import time; time.sleep(10)", ScanTimedOut),
        (
            "from pathlib import Path; import sys, time\n"
            "root = Path(sys.argv[-1]); root.mkdir()\n"
            "(root / 'large').write_bytes(bytes(100))\n"
            "time.sleep(10)",
            ScanLimitExceeded,
        ),
        (
            "from pathlib import Path; import sys\n"
            "root = Path(sys.argv[-1]); root.mkdir()\n"
            "(root / 'large').write_bytes(bytes(100))",
            ScanLimitExceeded,
        ),
    ],
)
def test_failed_clone_cleans_temporary_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    script: str,
    error: type[Exception],
) -> None:
    executable = tmp_path / "fake-git"
    executable.write_text(f"#!{sys.executable}\n{script}\n", encoding="utf-8")
    executable.chmod(0o700)
    monkeypatch.setattr(Git, "GIT_PYTHON_GIT_EXECUTABLE", str(executable))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with (
        pytest.raises(error),
        git_repository.downloaded_repository(URL, 50, monotonic() + 1),
    ):
        pytest.fail("Unexpected successful clone")
    assert list(tmp_path.iterdir()) == [executable]


def post_scan(url: str) -> Response:
    async def send() -> Response:
        async with AsyncClient(
            transport=ASGITransport(app=create_app()),
            base_url="http://testserver",
        ) as client:
            return await client.post("/api/v1/repositories/scan", json={"url": url})

    return asyncio.run(send())


def test_scan_api_success(local_clone: list[Path]) -> None:
    response = post_scan(URL)
    assert response.status_code == HTTPStatus.OK
    payload = response.json()
    assert payload["repository"]["url"] == f"{URL}.git"
    assert payload["files"][1] == {
        "path": "main.py",
        "size_bytes": 9,
        "language": "Python",
    }
    assert payload["file_count"] == 3
    assert not local_clone[0].parent.exists()


def test_scan_api_rejects_disallowed_host(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_clone(*args: object) -> None:
        pytest.fail("Invalid URL reached Git")

    monkeypatch.setattr(git_repository, "clone_repository", unexpected_clone)
    assert post_scan("https://example.com/a/b").status_code == 422


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (RepositoryUnavailable, HTTPStatus.BAD_GATEWAY),
        (ScanLimitExceeded, HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
        (ScanTimedOut, HTTPStatus.GATEWAY_TIMEOUT),
        (OSError, HTTPStatus.INTERNAL_SERVER_ERROR),
    ],
)
def test_scan_api_maps_errors(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception], status: HTTPStatus
) -> None:
    def failed_clone(*args: object) -> None:
        raise error("test error")

    monkeypatch.setattr(git_repository, "clone_repository", failed_clone)
    assert post_scan(URL).status_code == status


def test_invalid_url_response_does_not_reflect_credentials() -> None:
    response = post_scan(
        "https://user:synthetic-test-password@github.com/example/project"
    )
    assert response.status_code == 422
    assert "synthetic-test-password" not in response.text
    assert response.json()["detail"][0]["loc"] == ["body", "url"]
