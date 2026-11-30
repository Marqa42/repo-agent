from pydantic import BaseModel

from app.schemas.repository import RepositoryInfo


class AnalysisEvidence(BaseModel):
    id: int
    observation: str
    path: str | None = None
    start_line: int | None = None
    end_line: int | None = None


class AnalysisHypothesis(BaseModel):
    hypothesis: str
    evidence_ids: list[int]


class ProjectAnalysis(BaseModel):
    project_name: str
    description: str | None
    purpose: str | None
    languages: list[str]
    detected_technologies: list[str]
    possible_features: list[AnalysisHypothesis]
    architecture_summary: str | None
    evidence: list[AnalysisEvidence]
    limitations: list[str]


class RepositoryAnalysisResult(BaseModel):
    repository: RepositoryInfo
    analysis: ProjectAnalysis
