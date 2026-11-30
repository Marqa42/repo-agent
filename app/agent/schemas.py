from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from app.schemas.analysis import ProjectAnalysis


class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class PageArguments(ToolArguments):
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)


class PathArguments(ToolArguments):
    path: str = Field(min_length=1, max_length=4096)


class ReadArguments(PathArguments):
    start_line: int | None = Field(ge=1)
    end_line: int | None = Field(ge=1)


class SearchArguments(ToolArguments):
    query: str = Field(min_length=1, max_length=160)
    offset: int = Field(ge=0)


class DependencyArguments(PageArguments):
    path: str | None = Field(max_length=4096)


class ToolCall(BaseModel):
    call_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    arguments: str


class LineRange(BaseModel):
    path: str
    start_line: int
    end_line: int


class ToolResult(BaseModel):
    status: Literal["ok", "error"]
    data: dict[str, JsonValue] = Field(default_factory=dict)
    sources: list[LineRange] = Field(default_factory=list)
    error: str | None = None


class ToolExchange(BaseModel):
    call: ToolCall
    result: ToolResult


class AgentTurn(BaseModel):
    calls: list[ToolCall] = Field(default_factory=list)
    analysis: ProjectAnalysis | None = None


@dataclass(frozen=True)
class AgentRequest:
    instructions: str
    input: list[dict[str, JsonValue]]
    tools: list[dict[str, JsonValue]]
    charge_retry: Callable[[], None]


class PythonAnalysisArguments(ToolArguments):
    path: str | None = Field(min_length=1, max_length=4096)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=8)


class ArchitectureArguments(ToolArguments):
    max_nodes: int = Field(ge=1, le=16)
    max_edges: int = Field(ge=0, le=48)
