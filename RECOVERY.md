# Polyp localization · How long did the validation scores take to recover?

**Team project · Varsha S Rao and collaborators**

## The largest drop came at epoch 15

All four mean average precision (mAP) scores had their largest one-epoch decline between epochs 14 and 15. By epoch 18, all four had regained their epoch 14 values and stayed above them through the end of the 25-epoch log.

| Target and overlap | Epoch 14 | Epoch 15 | Drop in percentage points | First return | Held through epoch 25 from |
|---|---:|---:|---:|---:|---:|
| Boxes, 0.50 | 85.1% | 73.8% | 11.3 | 18 | 18 |
| Boxes, 0.50–0.95 | 60.9% | 47.6% | 13.3 | 16 | 18 |
| Rectangles, 0.50 | 84.1% | 74.2% | 9.9 | 17 | 17 |
| Rectangles, 0.50–0.95 | 60.1% | 47.8% | 12.3 | 18 | 18 |

## Why the first rebound can mislead

Box mAP averaged over overlap thresholds from 0.50 to 0.95 fell from 60.9% to 47.6%. At epoch 16 it reached 61.4%, then slipped to 59.0% at epoch 17. At epoch 18 it reached 62.9% and remained above 60.9% for the rest of the log.

For box mAP at 0.50, the epoch 17 value of 85.0% was still 0.1 percentage point below the 85.1% baseline at the precision reported. A return counts when the recorded score matches or exceeds its own baseline.

## Method and limits

The script uses [validation.py](validation.py) to read the 25 rows of [epochs.csv](results/epochs.csv). It subtracts each new score from its predecessor across 24 transitions per series. For each largest positive drop, it reports the first subsequent return to the pre-drop score and the earliest return that holds through the final epoch. It preserves ties and leaves missing returns as null. The separate checkpoint evaluation is excluded.

All four series come from the same training run and the same 200 validation images. The rectangular masks were derived from bounding boxes. They cannot establish contour accuracy. The log cannot explain the decline or establish performance on an independent test set. The sustained return is a retrospective observation that requires later scores.

## Reproduce the comparison

Run from the existing polyp-localization repository root with Python 3.12. The analysis requires only the standard library and the existing validation files.

```sh
python recovery.py
python -m unittest -v test_recovery
```

The output includes the aggregate epoch scores and recovery events. No training or inference was repeated. No images, annotations, model weights or individual predictions are required.
