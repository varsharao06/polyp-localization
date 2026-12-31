"""Find the largest one-epoch mAP loss and track recovery in the validation log."""

import json
from itertools import pairwise

from validation import load, score


def declines(values):
    """Keep all ties for the largest positive drop. Number epochs from one."""
    series = [score(v) for v in values]
    if len(series) < 2:
        raise ValueError("Expected at least two epochs")
    drops = [before - after for before, after in pairwise(series)]
    largest = max(drops)
    if largest <= 0:
        return []
    events = []
    for i, drop in enumerate(drops):
        if drop != largest:
            continue
        baseline = series[i]
        first = next(
            (j + 1 for j in range(i + 2, len(series)) if series[j] >= baseline), None
        )
        last_below = max(j for j in range(i + 1, len(series)) if series[j] < baseline)
        events.append(
            {
                "before_epoch": i + 1,
                "after_epoch": i + 2,
                "drop_points": float(100 * drop),
                "first_return": first,
                "held_through_end": last_below + 2
                if last_below + 1 < len(series)
                else None,
            }
        )
    return events


def audit():
    report = {}
    for target in ("box", "rectangle"):
        rows = load(target)
        for metric in ("map50", "map50_95"):
            values = [getattr(row, metric) for row in rows]
            report[f"{target}_{metric}"] = {
                "percent": [float(100 * v) for v in values],
                "events": declines(values),
            }
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
