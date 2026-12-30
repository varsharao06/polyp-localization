import csv
import unittest
from decimal import Decimal

from validation import SOURCE, frontier, leaders, load, parse, score


class ValidationTests(unittest.TestCase):
    def test_both_frontiers(self):
        for target in ("box", "rectangle"):
            self.assertEqual([e.number for e in frontier(load(target))], [22, 25])

    def test_peak_recall(self):
        rows = load("box")
        (winner,) = leaders(rows, "recall")
        self.assertEqual(winner.number, 22)
        self.assertEqual(winner.recall - rows[-1].recall, Decimal("0.025"))
        self.assertEqual(rows[-1].precision - winner.precision, Decimal("0.024"))

    def test_recall_boundary(self):
        rows = load("box")
        for floor, expected in [("0", 25), ("0.830", 25), ("0.831", 22), ("0.855", 22)]:
            self.assertEqual(
                [e.number for e in leaders(rows, "precision", floor)], [expected]
            )
        self.assertEqual(leaders(rows, "precision", "0.856"), [])

    def test_tied_rectangle_scores(self):
        self.assertEqual(
            [e.number for e in leaders(load("rectangle"), "map50")], [22, 24]
        )

    def test_checkpoint_excluded(self):
        (peak,) = leaders(load("box"), "map50")
        self.assertEqual((peak.number, peak.map50), (25, Decimal("0.900")))

    def test_all_recall_floors(self):
        for target in ("box", "rectangle"):
            rows = load(target)
            for step in range(1001):
                floor = Decimal(step) / 1000
                best = leaders(rows, "precision", floor)
                self.assertEqual(
                    [e.number for e in best],
                    [25] if step <= 830 else [22] if step <= 855 else [],
                )

    def test_invalid_scores(self):
        for value in ("NaN", "Infinity", "", None, "-0.001", "1.001"):
            with self.assertRaises(ValueError):
                score(value)

    def test_missing_or_repeated_epoch(self):
        with SOURCE.open(newline="") as source:
            rows = list(csv.DictReader(source))
        for invalid in (rows[:-1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                parse(invalid, "box")
