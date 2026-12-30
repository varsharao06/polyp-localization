"""Read aggregate timing lines from one saved polyp video run."""

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

RECORD = Path(__file__).with_name("video_run.txt")
HEADER = re.compile(r"Resolution: (\d+)x(\d+) \| FPS: (\d+) \| Total Frames: (\d+)")
PROGRESS = re.compile(r"Progress: (\d+)/(\d+) frames processed\.\.\.")
DONE = re.compile(r"(?:✅ )?Processing Complete in (\d+(?:\.\d+)?)s!")


@dataclass(frozen=True)
class Run:
    width: int
    height: int
    reported_fps: int
    frames: int
    seconds: float

    @property
    def throughput(self):
        return self.frames / self.seconds

    @property
    def average_ms(self):
        return 1000 * self.seconds / self.frames

    @property
    def nominal_duration(self):
        return self.frames / self.reported_fps


def read_run(text):
    """Allow omitted intermediate updates, but require a complete final count."""
    header = None
    last = 0
    elapsed = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Resolution:"):
            match = HEADER.fullmatch(line)
            if header or not match:
                raise ValueError("Expected one resolution and frame count")
            header = tuple(map(int, match.groups()))
            if min(header) <= 0:
                raise ValueError("Expected positive dimensions, FPS and frame count")
        elif line.startswith("Progress:"):
            match = PROGRESS.fullmatch(line)
            if not header or elapsed is not None or not match:
                raise ValueError("Unexpected progress line")
            count, total = map(int, match.groups())
            if total != header[-1] or not last < count <= total:
                raise ValueError("Inconsistent progress counts")
            last = count
        elif "Processing Complete in" in line:
            match = DONE.match(line)
            if not header or elapsed is not None or last != header[-1] or not match:
                raise ValueError("Expected one completed run")
            elapsed = float(match[1])
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Elapsed time must be finite and positive")
    if not header or elapsed is None:
        raise ValueError("Missing completed video run")
    return Run(*header, elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log",
        nargs="?",
        type=Path,
        default=RECORD,
        help="Plain text output for one run",
    )
    args = parser.parse_args()
    try:
        run = read_run(args.log.read_text(encoding="utf-8"))
    except OSError:
        parser.error("Cannot read the timing log")
    except ValueError as error:
        parser.error(str(error))
    print(f"{run.frames:,} frames at {run.width} x {run.height} in {run.seconds:.2f} s")
    print(f"Offline throughput {run.throughput:.2f} frames/s")
    print(f"Mean loop time per frame {run.average_ms:.2f} ms")
    print(
        f"Nominal duration at reported {run.reported_fps} FPS {run.nominal_duration:.3f} s"
    )
    print(f"Throughput / reported frame rate {run.throughput / run.reported_fps:.2f}x")


if __name__ == "__main__":
    main()
