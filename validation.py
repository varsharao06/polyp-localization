"""Compare rounded precision and recall across the recorded validation epochs."""

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

SOURCE = Path(__file__).with_name("results") / "epochs.csv"


@dataclass(frozen=True)
class Epoch:
    number: int
    precision: Decimal
    recall: Decimal
    map50: Decimal
    map50_95: Decimal


def score(value):
    try:
        result = Decimal(value)
    except (InvalidOperation, TypeError) as exc:
        raise ValueError("Expected a decimal score.") from exc
    if not result.is_finite() or not 0 <= result <= 1:
        raise ValueError("Score must be finite and between zero and one.")
    return result


def parse(rows, target):
    if target not in ("box", "rectangle"):
        raise ValueError("Unknown target.")
    fields = ("precision", "recall", "map50", "map50_95")
    epochs = [
        Epoch(int(row["epoch"]), *(score(row[f"{target}_{field}"]) for field in fields))
        for row in rows
    ]
    if [e.number for e in epochs] != list(range(1, 26)):
        raise ValueError("Expected epochs 1 through 25 in order.")
    return epochs


def load(target):
    with SOURCE.open(newline="", encoding="utf-8") as source:
        return parse(csv.DictReader(source), target)


def frontier(epochs):
    """Keep epochs no other row beats on one axis while matching or beating the other."""
    return [
        e
        for e in epochs
        if not any(
            other.precision >= e.precision
            and other.recall >= e.recall
            and (other.precision > e.precision or other.recall > e.recall)
            for other in epochs
        )
    ]


def leaders(epochs, metric, minimum_recall=Decimal(0)):
    """Return every tie at the recorded precision, without using the checkpoint row."""
    minimum_recall = score(minimum_recall)
    eligible = [e for e in epochs if e.recall >= minimum_recall]
    if not eligible:
        return []
    best = max(getattr(e, metric) for e in eligible)
    return [e for e in eligible if getattr(e, metric) == best]


def numbers(rows):
    return ", ".join(str(e.number) for e in rows) or "none"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-recall",
        type=score,
        default=Decimal(0),
        help="Inclusive recall floor as a fraction from 0 to 1",
    )
    args = parser.parse_args()
    for target in ("box", "rectangle"):
        epochs = load(target)
        print(f"\n{target.title()} validation")
        print("Precision and recall frontier", numbers(frontier(epochs)))
        for metric in ("precision", "recall", "map50", "map50_95"):
            winners = leaders(epochs, metric)
            print(
                f"{metric} peak {getattr(winners[0], metric):.1%} at epoch(s) {numbers(winners)}"
            )
        chosen = leaders(epochs, "precision", args.min_recall)
        print(
            f"Highest precision at recall >= {args.min_recall}: epoch(s) {numbers(chosen)}"
        )
        for e in chosen:
            print(
                f"  Epoch {e.number}  precision {e.precision:.1%}  recall {e.recall:.1%}"
            )
