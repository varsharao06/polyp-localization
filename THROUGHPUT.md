# Polyp video throughput audit

**Team project · Varsha S Rao and collaborators**

A saved run of the original polyp localization notebook processed 5,001 frames in 126.11 seconds. This audit checks the completion log and explains the difference between the total processing rate and the FPS displayed on each annotated frame.

## One completed offline run

| Quantity | Value |
|---|---:|
| Frame dimensions | 768 × 576 |
| Reported video rate | 24 FPS |
| Processed / expected frames | 5,001 / 5,001 |
| Elapsed time | 126.11 s |
| Average processing rate | 39.66 frames/s |
| Average time per frame | 25.22 ms |

The average rate is the final frame count divided by elapsed seconds. Dividing the elapsed milliseconds by that count gives the average cost per frame. The notebook rounded the elapsed time to two decimals.

At the reported 24 FPS, 5,001 frames correspond to 208.375 seconds of playback. Processing averaged 1.65 times that rate. The notebook converted the source rate to an integer and used 30 if the converted rate was zero. The exact source timestamps are unavailable, so the playback duration is an estimate.

## What the timers measured

The original script loaded the model and opened the video reader and writer before it started the run timer. That timer included reading frames, prediction at confidence 0.35, drawing boxes and available masks, checking image conditions, drawing overlays, writing frames, logging progress and releasing both video handles. It stopped before the subsequent conversion for browser playback.

The on-screen counter started after a frame was read and stopped before the counter was drawn and the frame was written. It used the reciprocal of the time for that part of a single frame, with a small offset. The saved log provides no series of those values.

## What the evidence supports

The source log contains 101 progress updates through frame 5,001 and a completion message. The notebook reported an output limit after printing the elapsed time. The three retained lines in `video_run.txt` preserve the dimensions, rate, counts and time while omitting filenames and paths.

The final count matches the reported total. The log cannot verify output file integrity, frame-level latency, dropped frames during live capture or detection quality. The run does not establish real-time performance. The existing repository's video command omits the annotator and writer, so its workload differs. The historical video was not rerun.

## Reproduce the calculation

Run these commands from the repository root with Python 3.10 or later. The timing analysis uses only the standard library.

```sh
python video_timing.py
python -m unittest -v test_video_timing
```

For a private check, pass a plain-text copy of one notebook run's console output to `video_timing.py`. The checker requires one header, increasing progress counts, a matching final total and a positive completion time. Intermediate progress lines are optional. It prints numeric summaries and leaves the input local.
