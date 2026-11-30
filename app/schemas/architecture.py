from pydantic import BaseModel, Field

from app.analysis.python_ast import Location
from app.schemas.repository import RepositoryInfo


class ArchitectureNode(BaseModel):
    path: str
    module: str | None = None
    package_path: str | None = None
    incoming: list[str] = Field(default_factory=list)
    outgoing: list[str] = Field(default_factory=list)


class ArchitectureEdge(BaseModel):
    source: str
    target: str
    location: Location
    occurrences: int = 1


class ArchitectureGroup(BaseModel):
    package: str
    path: str
    members: list[str]


class UnresolvedImport(BaseModel):
    location: Location
    module: str | None
    level: int
    names: list[str]


class ArchitectureWarning(BaseModel):
    code: str
    message: str
    path: str | None = None
    line: int | None = None


class ArchitectureGraph(BaseModel):
    nodes: list[ArchitectureNode]
    edges: list[ArchitectureEdge]
    groups: list[ArchitectureGroup]
    unresolved_imports: list[UnresolvedImport]
    warnings: list[ArchitectureWarning]
    partial: bool
    omitted_nodes: int = 0
    omitted_edges: int = 0
    omitted_unresolved_imports: int = 0


class MermaidDiagram(BaseModel):
    code: str
    omitted_nodes: int
    omitted_edges: int


class RepositoryArchitectureResult(BaseModel):
    repository: RepositoryInfo
    graph: ArchitectureGraph
    mermaid: MermaidDiagram
