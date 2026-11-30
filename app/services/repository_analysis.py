from pathlib import PurePosixPath

from pydantic import BaseModel, ValidationError

from app.llm.errors import LLMError, LLMErrorKind
from app.llm.models import LLMRequest, LLMResponse
from app.llm.provider import LLMProvider
from app.schemas.analysis import (
    AnalysisEvidence,
    AnalysisHypothesis,
    ProjectAnalysis,
    RepositoryAnalysisResult,
)
from app.schemas.repository import RepositoryScanResult
from app.services.repository_scan import LANGUAGES

MAX_CONTEXT_BYTES = 4096
KNOWN_LANGUAGES = frozenset(LANGUAGES.values())
TOOL_MARKERS = {
    "cargo.toml": "Cargo manifest",
    "composer.json": "Composer manifest",
    "gemfile": "Bundler manifest",
    "go.mod": "Go module manifest",
    "package.json": "Node.js ecosystem manifest",
    "pipfile": "Pipenv manifest",
    "poetry.lock": "Poetry lockfile",
    "pom.xml": "Maven manifest",
    "pyproject.toml": "Python project configuration",
    "uv.lock": "uv lockfile",
    "build.gradle": "Gradle build file",
    "build.gradle.kts": "Gradle Kotlin DSL build file",
}
DIRECTORY_MARKERS = {
    "app": "Application directory marker",
    "src": "Source directory marker",
    "tests": "Test directory marker",
    "docs": "Documentation directory marker",
    ".github/workflows": "GitHub Actions workflow directory marker",
}
PRACTICE_MARKERS = {
    "tests": "The repository may include automated tests.",
    "docs": "The repository may include structured documentation.",
    ".github/workflows": "The repository may define automated workflows.",
}


class AnalysisContext(BaseModel):
    evidence: list[AnalysisEvidence]
    architecture_ids: list[int]
    hypotheses: dict[int, AnalysisHypothesis]


def build_context(
    scan: RepositoryScanResult,
) -> tuple[AnalysisContext, list[str], list[str]]:
    # Only server-defined labels and aggregates cross the provider boundary.
    # Repository-controlled paths are used for exact marker matching locally.
    manifests = {PurePosixPath(path).name.casefold() for path in scan.dependency_files}
    technologies = sorted(
        {label for name, label in TOOL_MARKERS.items() if name in manifests}
    )
    languages = sorted(KNOWN_LANGUAGES.intersection(scan.languages))
    observations = [
        f"Scanned text files: {scan.file_count}.",
        *(
            f"{name}: {scan.languages[name]} file(s) by extension."
            for name in languages
        ),
        *(f"Found a {label}." for label in technologies),
    ]
    if scan.readme_files:
        observations.append("Found at least one README filename.")

    context = AnalysisContext(
        evidence=[
            AnalysisEvidence(id=index, observation=observation)
            for index, observation in enumerate(observations, start=1)
        ],
        architecture_ids=[],
        hypotheses={},
    )
    directories = set(scan.directories)
    for name, label in DIRECTORY_MARKERS.items():
        if name not in directories:
            continue
        evidence_id = len(context.evidence) + 1
        context.evidence.append(
            AnalysisEvidence(id=evidence_id, observation=f"{label}: `{name}`.")
        )
        context.architecture_ids.append(evidence_id)
        if name in PRACTICE_MARKERS:
            context.hypotheses[evidence_id] = AnalysisHypothesis(
                hypothesis=PRACTICE_MARKERS[name], evidence_ids=[evidence_id]
            )
    return context, languages, technologies


def select_ids(ids: list[int], allowed: set[int]) -> list[int]:
    if len(ids) > 5 or len(set(ids)) != len(ids) or not set(ids) <= allowed:
        raise LLMError(LLMErrorKind.INVALID_RESPONSE)
    return ids


async def analyze_repository(
    scan: RepositoryScanResult, provider: LLMProvider
) -> RepositoryAnalysisResult:
    context, languages, technologies = build_context(scan)
    context_json = context.model_dump_json(exclude_unset=True)
    if len(context_json.encode("utf-8")) > MAX_CONTEXT_BYTES:
        raise LLMError(LLMErrorKind.INVALID_RESPONSE)

    try:
        selection = LLMResponse.model_validate(
            await provider.analyze(LLMRequest(context_json=context_json))
        )
    except ValidationError:
        raise LLMError(LLMErrorKind.INVALID_RESPONSE) from None

    evidence = {item.id: item.observation for item in context.evidence}
    description_ids = select_ids(selection.description_evidence, set(evidence))
    architecture_ids = select_ids(
        selection.architecture_evidence, set(context.architecture_ids)
    )
    hypothesis_ids = select_ids(selection.possible_features, set(context.hypotheses))

    return RepositoryAnalysisResult(
        repository=scan.repository,
        analysis=ProjectAnalysis(
            project_name=scan.repository.name,
            description=" ".join(evidence[item] for item in description_ids) or None,
            purpose=None,
            languages=languages,
            detected_technologies=technologies,
            possible_features=[context.hypotheses[item] for item in hypothesis_ids],
            architecture_summary=" ".join(evidence[item] for item in architecture_ids)
            or None,
            evidence=context.evidence,
            limitations=[
                "Only allowlisted metadata signals were analyzed.",
                "Languages are inferred from extensions. Manifest names do not "
                "confirm individual dependencies.",
                "Project purpose, product features and runtime architecture "
                "cannot be verified from this metadata.",
            ],
        ),
    )
