# Polyp localization validation trade-offs

**Team project · Varsha S Rao and collaborators**

Which training epoch had the highest precision while meeting a given recall requirement? This audit compares the 25 validation reports from the original YOLOv8n-seg training log. It keeps the later checkpoint evaluation separate.

## Two epochs stand out

Epoch 22 had the highest box recall. Epoch 25 had the highest box precision. Moving from 22 to 25 increased precision by **2.4 percentage points** and decreased recall by **2.5 points**. Mean average precision (mAP) across overlap thresholds from 0.50 to 0.95 increased by 0.3 points.

| Epoch | Box precision | Box recall | Box mAP at 0.50 | Box mAP at 0.50–0.95 |
|---|---:|---:|---:|---:|
| 22 | 88.8% | 85.5% | 89.6% | 68.8% |
| 25 | 91.2% | 83.0% | 90.0% | 69.1% |

For every other epoch, at least one of these two matched or beat its precision and recall while improving at least one. This gives a two-epoch precision–recall frontier. The same two epochs form the frontier for the rectangular masks.

## Choosing a minimum recall

Using the rounded scores, epoch 25 leads on precision for any minimum recall up to and including 83.0%. Above 83.0% and through 85.5%, epoch 22 leads. No epoch meets a higher requirement. These cutoffs describe the saved summaries and can shift with rounding.

Precision measures the share of reported detections that matched a target. Recall measures the share of targets detected. The comparison filters existing summaries. It does not change a detection confidence threshold or reconstruct a precision–recall curve. The operating threshold may differ across epochs.

For the rectangular masks, epochs 22 and 24 tied at 89.6% mAP at 0.50 overlap. Epoch 25 had the highest mask mAP across 0.50–0.95 at 68.1%. These masks trace bounding box corners, so the scores cannot establish how closely predictions follow polyp boundaries.

## What the saved run supports

All 25 epochs used the same 200 validation images with 213 annotated instances. The saved checkpoint was evaluated again on that split and recorded 91.6% box precision, 83.1% recall and 90.1% mAP at 0.50. Its separate evaluation cannot identify the originating epoch from rounded scores alone.

The log reported no background-only validation images. Patient separation was undocumented. No independent test set or repeated training runs were available for this comparison. The scores cannot establish a false alarm rate for polyp-free examinations or a preferred setting for clinical use.

## Reproduce the comparison

The script reads the existing results/epochs.csv using Python 3.12 and the standard library. It reports every tie for each metric. The optional minimum recall is an inclusive fraction. The full test suite uses the dependencies in requirements.txt.

~~~bash
python validation.py
python validation.py --min-recall 0.85
python -m pip install -r requirements.txt
python -m unittest -v
~~~

All epoch rows and the separate checkpoint summary were checked against the original saved notebook output. No training or inference was repeated. The audit requires no images, annotations, individual predictions or model weights.
