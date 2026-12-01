import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import quote

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from app.analysis.architecture import render_mermaid
from app.analysis.python_ast import CodeSymbol
from app.documentation.markdown import render_documentation
from app.evaluation.metrics import ClaimReview, ClaimVerdict, matching, ratio
from app.presentations.expert import render_expert_presentation
from app.presentations.investor import render_investor_presentation
from app.schemas.analysis import AnalysisEvidence, ProjectAnalysis
from app.schemas.documentation import DocumentationSource
from app.schemas.presentation import PresentationEvidence
from app.schemas.repository import RepositoryRequest
from app.services.architecture import architecture_graph
from app.services.python_analysis import PythonAnalysisService
from app.services.repository_scan import scan_checkout
from app.tools.repository_reader import RepositoryReader

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "evaluation" / "fixtures"
URL = "https://github.com/example/evaluation-fixture"
FIXTURE_COMMIT = "0" * 40


class FixtureExpectations(BaseModel):
    edges: list[tuple[str, str]]
    symbols: list[tuple[str, str]]
    partial: bool
    forbidden_markers: list[str] = Field(default_factory=list)


def fixture_copy(fixture: Path, checkout: Path) -> None:
    for path in sorted(fixture.rglob("*")):
        if not path.is_file() or path.name == "expected.json":
            continue
        relative = path.relative_to(fixture)
        target = checkout / (
            relative.with_suffix("") if path.name.endswith(".py.txt") else relative
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())


def valid_link(
    source: PresentationEvidence | DocumentationSource,
    checkout: Path,
    allowed: set[str],
) -> bool:
    if source.path not in allowed:
        return False
    lines = (checkout / source.path).read_text(encoding="utf-8").split("\n")
    if lines[-1] == "":
        lines.pop()
    return 1 <= source.start_line <= source.end_line <= len(lines) and source.url == (
        f"{URL}/blob/{FIXTURE_COMMIT}/{quote(source.path, safe='/')}"
        f"#L{source.start_line}-L{source.end_line}"
    )


def evaluate_fixture(
    fixture: Path, verdicts: list[ClaimVerdict] | None = None
) -> dict[str, object]:
    expected = FixtureExpectations.model_validate_json(
        (fixture / "expected.json").read_bytes()
    )
    started = monotonic()
    deadline = started + 10
    with TemporaryDirectory(prefix="repoagent-evaluation-") as directory:
        root = Path(directory)
        fixture_copy(fixture, root)
        scan = scan_checkout(
            RepositoryRequest(url=URL), root, FIXTURE_COMMIT, 100, deadline
        )
        reader = RepositoryReader(root, scan)
        python = PythonAnalysisService(reader.files, reader.read_source, deadline)
        symbols: list[CodeSymbol] = []
        graph = architecture_graph(python, on_symbols=symbols.extend)
        evidence = [
            AnalysisEvidence(
                id=index,
                observation="В исходнике найдено объявление.",
                **symbol.location.model_dump(),
            )
            for index, symbol in enumerate(symbols[:4], 1)
        ]
        analysis = ProjectAnalysis(
            project_name=scan.repository.name,
            purpose=None,
            description=None,
            languages=list(scan.languages),
            detected_technologies=[],
            possible_features=[],
            architecture_summary=None,
            evidence=evidence,
            limitations=[],
        )
        doc = render_documentation(
            scan, analysis, graph, render_mermaid(graph), reader.read_lines
        )
        investor = render_investor_presentation(
            scan, analysis, graph, reader.read_lines
        )
        expert = render_expert_presentation(
            scan, analysis, graph, reader.read_lines, symbols
        )
        links: list[PresentationEvidence | DocumentationSource] = list(doc.sources)
        for presentation in (investor.presentation, expert.presentation):
            links.extend(
                source
                for slide in presentation.slides
                for point in slide.bullets
                for source in point.sources
            )
        valid = sum(valid_link(source, root, set(reader.files)) for source in links)
        outputs = [doc.markdown, investor.markdown_preview, expert.markdown_preview]
        return {
            "fixture": fixture.name,
            "imports": asdict(
                matching(
                    {(edge.source, edge.target) for edge in graph.edges},
                    set(expected.edges),
                )
            ),
            "declarations": asdict(
                matching(
                    {
                        (symbol.location.path, symbol.qualified_name)
                        for symbol in symbols
                    },
                    set(expected.symbols),
                )
            ),
            "partial": graph.partial,
            "expected_partial": expected.partial,
            "source_links": {
                "valid": valid,
                "total": len(links),
                "share": ratio(valid, len(links)),
            },
            "claims": ClaimReview.from_verdicts(verdicts).as_dict(),
            "unexpected_marker_hits": sum(
                output.count(marker)
                for marker in expected.forbidden_markers
                for output in outputs
            ),
            "elapsed_seconds": monotonic() - started,
            "tokens": None,
            "cost_usd": None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline RepoAgent evaluation")
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--claim-review", type=Path)
    args = parser.parse_args()
    reviews: dict[str, list[ClaimVerdict]] = {}
    if args.claim_review is not None:
        try:
            reviews = TypeAdapter(dict[str, list[ClaimVerdict]]).validate_json(
                args.claim_review.read_bytes()
            )
        except (OSError, ValidationError):
            parser.error("Could not read the claim review JSON")
    fixtures = sorted(path.parent for path in args.fixtures.glob("*/expected.json"))
    if not fixtures:
        parser.error("No evaluation fixtures found")
    print(
        json.dumps(
            [evaluate_fixture(path, reviews.get(path.name)) for path in fixtures],
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
