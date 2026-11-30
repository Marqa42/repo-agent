from typing import Literal

from pydantic import BaseModel

from app.schemas.repository import RepositoryInfo


class DocumentationSource(BaseModel):
    id: str
    kind: Literal["agent", "import"]
    url: str
    path: str
    start_line: int
    end_line: int


class RepositoryDocumentationResult(BaseModel):
    repository: RepositoryInfo
    markdown: str
    sources: list[DocumentationSource]
    warnings: list[str]
