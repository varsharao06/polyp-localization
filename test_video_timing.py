import unittest

from video_timing import RECORD, read_run

LOG = RECORD.read_text(encoding="utf-8")
HEADER, LAST, DONE = LOG.splitlines()


class VideoTimingTest(unittest.TestCase):
    def test_logged_values(self):
        run = read_run(LOG)
        self.assertEqual((run.width, run.height, run.reported_fps), (768, 576, 24))
        self.assertEqual((run.frames, run.seconds), (5001, 126.11))

    def test_throughput(self):
        run = read_run(LOG)
        self.assertAlmostEqual(run.throughput, 39.655856, places=6)
        self.assertAlmostEqual(run.average_ms, 25.216957, places=6)
        self.assertEqual(run.nominal_duration, 208.375)
        self.assertEqual(round(run.throughput / run.reported_fps, 2), 1.65)

    def test_incomplete_log(self):
        for missing in (HEADER, LAST, DONE):
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                read_run(LOG.replace(missing, ""))

    def test_short_run_or_mismatched_total(self):
        for change in ("5000/5001", "5001/5000"):
            with self.assertRaises(ValueError):
                read_run(LOG.replace("5001/5001", change))

    def test_bad_time_or_rate(self):
        for value in ("126.11", "24"):
            with self.assertRaises(ValueError):
                read_run(LOG.replace(value, "0"))

    def test_ambiguous_progress_or_multiple_runs(self):
        for text in (LOG.replace(LAST, LAST + "\n" + LAST), LOG + LOG):
            with self.assertRaises(ValueError):
                read_run(text)

    def test_intermediate_progress(self):
        self.assertEqual(
            read_run(
                LOG.replace(LAST, "Progress: 5000/5001 frames processed...\n" + LAST)
            ),
            read_run(LOG),
        )
