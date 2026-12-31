"""Check recovery against the saved validation log and its subsequences."""

import unittest

from recovery import audit, declines
from validation import load


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.scores = [row.map50_95 for row in load("box")]

    def test_all_series(self):
        report = audit()
        self.assertEqual(len(report), 4)
        for row in report.values():
            self.assertEqual(len(row["percent"]), 25)
            (event,) = row["events"]
            self.assertEqual((event["before_epoch"], event["after_epoch"]), (14, 15))

    def test_losses_and_returns(self):
        expected = {
            "box_map50": (11.3, 18, 18),
            "box_map50_95": (13.3, 16, 18),
            "rectangle_map50": (9.9, 17, 17),
            "rectangle_map50_95": (12.3, 18, 18),
        }
        for name, row in audit().items():
            (event,) = row["events"]
            self.assertEqual(
                (
                    event["drop_points"],
                    event["first_return"],
                    event["held_through_end"],
                ),
                expected[name],
            )

    def test_no_return_before_end(self):
        (event,) = declines(self.scores[:15])
        self.assertIsNone(event["first_return"])
        self.assertIsNone(event["held_through_end"])

    def test_return_does_not_hold(self):
        (event,) = declines(self.scores[:17])
        self.assertEqual(event["first_return"], 16)
        self.assertIsNone(event["held_through_end"])

    def test_final_epoch_return(self):
        (event,) = declines(self.scores[:16])
        self.assertEqual(event["held_through_end"], 16)

    def test_non_decreasing_span(self):
        self.assertEqual(declines(self.scores[2:6]), [])

    def test_ties_and_equal_return(self):
        pair = self.scores[13:15]
        events = declines(pair + pair)
        self.assertEqual([event["after_epoch"] for event in events], [2, 4])
        self.assertEqual(events[0]["first_return"], 3)
        self.assertIsNone(events[0]["held_through_end"])

    def test_short_input(self):
        with self.assertRaises(ValueError):
            declines(self.scores[:1])

    def test_invalid_measurement(self):
        with self.assertRaises(ValueError):
            declines([self.scores[0], "NaN"])


if __name__ == "__main__":
    unittest.main()
