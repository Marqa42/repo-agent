from dataclasses import asdict, dataclass
from typing import Literal, Self

type ClaimVerdict = Literal[
    "supported", "marked_hypothesis", "unsupported", "unreviewed"
]


@dataclass(frozen=True)
class MatchMetrics:
    matched: int
    predicted: int
    expected: int
    precision: float | None
    recall: float | None


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def matching[T](predicted: set[T], expected: set[T]) -> MatchMetrics:
    matched = len(predicted & expected)
    return MatchMetrics(
        matched,
        len(predicted),
        len(expected),
        ratio(matched, len(predicted)),
        ratio(matched, len(expected)),
    )


@dataclass(frozen=True)
class ClaimReview:
    reviewed: int
    unsupported: int | None
    unreviewed: int | None

    @classmethod
    def from_verdicts(cls, verdicts: list[ClaimVerdict] | None) -> Self:
        if verdicts is None:
            return cls(reviewed=0, unsupported=None, unreviewed=None)
        unreviewed = verdicts.count("unreviewed")
        reviewed = len(verdicts) - unreviewed
        return cls(
            reviewed=reviewed,
            unsupported=verdicts.count("unsupported") if reviewed else None,
            unreviewed=unreviewed,
        )

    def as_dict(self) -> dict[str, int | None]:
        return asdict(self)
