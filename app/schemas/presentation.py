from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.repository import RepositoryInfo

MAX_SLIDES = 8
MAX_TITLE = 100
MAX_POINTS = 4
MAX_POINT_TEXT = 220

type ClaimType = Literal["fact", "hypothesis", "unknown"]


class PresentationEvidence(BaseModel):
    kind: Literal["agent", "import", "symbol"]
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    url: str


class PresentationPoint(BaseModel):
    status: ClaimType
    text: str = Field(min_length=1, max_length=MAX_POINT_TEXT)
    sources: list[PresentationEvidence] = Field(default_factory=list, max_length=2)


class PresentationSlide(BaseModel):
    title: str = Field(min_length=1, max_length=MAX_TITLE)
    kind: Literal[
        "overview",
        "problem",
        "solution",
        "technology",
        "architecture",
        "readiness",
        "risks",
        "potential",
        "structure",
        "symbols",
        "dependencies",
        "assessment",
    ]
    bullets: list[PresentationPoint] = Field(min_length=1, max_length=MAX_POINTS)


class InvestorPresentation(BaseModel):
    slides: list[PresentationSlide] = Field(min_length=1, max_length=MAX_SLIDES)


class InvestorPresentationResult(BaseModel):
    repository: RepositoryInfo
    presentation: InvestorPresentation
    markdown_preview: str
    warnings: list[str]


class ExpertPresentation(BaseModel):
    slides: list[PresentationSlide] = Field(min_length=1, max_length=MAX_SLIDES)


class ExpertPresentationResult(BaseModel):
    repository: RepositoryInfo
    presentation: ExpertPresentation
    markdown_preview: str
    warnings: list[str]
