import re
from typing import Annotated

from pydantic import AfterValidator, BaseModel, StringConstraints

GITHUB_URL = re.compile(
    r"(?i:https://github\.com)/"
    r"(?P<owner>[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,37}[a-zA-Z0-9])?)/"
    r"(?P<name>[a-zA-Z0-9_.-]{1,104})/?"
)


def normalize_repository_url(value: str) -> str:
    match = GITHUB_URL.fullmatch(value)
    if match is None:
        raise ValueError("Expected an HTTPS GitHub repository URL")
    owner = match["owner"]
    name = match["name"].removesuffix(".git")
    if name in {"", ".", ".."} or len(name) > 100:
        raise ValueError("Invalid GitHub repository name")
    return f"https://github.com/{owner}/{name}.git"


class RepositoryRequest(BaseModel):
    url: Annotated[
        str, StringConstraints(max_length=164), AfterValidator(normalize_repository_url)
    ]


class RepositoryInfo(BaseModel):
    url: str
    owner: str
    name: str
    commit_hash: str


class FileInfo(BaseModel):
    path: str
    size_bytes: int
    language: str | None = None


class RepositoryScanResult(BaseModel):
    repository: RepositoryInfo
    files: list[FileInfo]
    directories: list[str]
    file_count: int
    languages: dict[str, int]
    readme_files: list[str]
    dependency_files: list[str]
