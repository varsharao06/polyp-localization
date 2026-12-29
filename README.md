# Polyp localization in colonoscopy images

**Team project · Varsha S Rao and collaborators**

The team trained YOLOv8n-seg to locate polyps in colonoscopy images. The best checkpoint reached **90.1% box mAP at 0.50 overlap** on 200 validation images. The model has one class, polyp. It provides no malignancy classification.

## How to interpret the masks

The training code converted each bounding box into a polygon by tracing its four corners. The model learned from those rectangles. A prediction can match the training target while including background around the polyp. The mask scores therefore describe agreement with rectangles. Assessing polyp boundaries would require independently annotated contours.

![Training loss and validation mean average precision over the 25 recorded epochs](training.png)

## Recorded validation results

The Colab log contains 25 training summaries followed by a separate evaluation of the saved best checkpoint. Both use the same validation split, with **213 annotated instances in 200 images**.

| Evaluation | Precision | Recall | mAP at 0.50 | mAP at 0.50–0.95 |
|:--|--:|--:|--:|--:|
| Best checkpoint · boxes | 91.6% | 83.1% | 90.1% | 69.2% |
| Best checkpoint · rectangles | 90.8% | 82.6% | 89.9% | 67.9% |
| Epoch 25 · boxes | 91.2% | 83.0% | 90.0% | 69.1% |
| Epoch 25 · rectangles | 91.2% | 83.0% | 89.5% | 68.1% |

Mean average precision (mAP) summarizes performance across confidence thresholds. The stricter column averages overlap thresholds from 0.50 to 0.95. Each score comes from the saved training log, rounded to its recorded precision.

## Dataset and training

The notebook matched 1,000 images to bounding boxes in JSON. It split records at random with seed 42, using 800 for training and 200 for validation. Images were resized to 640 × 640. The log shows zero background-only images in either split. It cannot establish performance on polyp-free examinations. Patient separation and an independent test set were not documented.

The notebook recorded a local folder name without a download link. [HyperKvasir](https://datasets.simula.no/hyper-kvasir/) is a possible source based on the annotation layout and image count. The exact dataset and release remain unconfirmed.

The original run used YOLOv8n-seg pretrained weights, Ultralytics 8.4.115, PyTorch 2.11.0 with CUDA 12.8 and one Tesla T4. Training ran for 25 epochs at batch size 16. Automatic optimizer selection chose AdamW with an initial learning rate of 0.002. The training seed was 0.

## Review without private inputs

From the repository root in a Python 3.12 virtual environment, run the following commands.

~~~bash
python -m pip install -r requirements.txt
python -m unittest -v
python plot.py
~~~

Open the notebook locally to inspect the recorded metrics. The plot and tests run without images, video or weights. The CSV contains per-epoch losses and validation metrics. The JSON keeps the checkpoint evaluation separate.

## Optional local workflow

The original notebook wrote detection labels before replacing them with four-corner polygons. The revised pipeline writes only the final polygons to a new folder. It fails on missing inputs and inconsistent dimensions. The order of the JSON records matters for reproducing the split.

With authorized local inputs, use a private working directory. The source folder must contain an images directory and bounding-boxes.json. Model commands also require a compatible PyTorch and Ultralytics installation and trusted local weights.

~~~bash
python prepare.py private/segmented-images private/prepared
python model.py train private/prepared/dataset.yaml private/yolov8n-seg.pt
python model.py video private/input.mp4 runs/localization/weights/best.pt
~~~

The video command keeps the original 0.35 confidence threshold. It reports total frames and counts of frames with predicted boxes or brightness, sharpness and color flags. The color rules only measure the fraction of pixels inside fixed HSV ranges. The review version omits the annotated video, inline player and procedural alerts. Training artifacts stay local.

The optional extractor reads the original notebook locally and writes aggregate results into a fresh directory. The repository excludes source images, annotations, video frames, individual predictions, weights, Drive paths and the original notebook with its outputs. The preparation, training and video commands have not been rerun on private inputs.
