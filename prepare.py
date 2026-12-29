"""Rebuild the notebook's box-derived labels inside a private workspace."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from sklearn.model_selection import train_test_split
import yaml


def rectangle(box, width, height):
    """YOLO class 0 followed by clockwise corners, starting at the top left."""
    x1, y1, x2, y2 = (box[k] for k in ("xmin","ymin","xmax","ymax"))
    if not all(math.isfinite(v) for v in [x1,y1,x2,y2,width,height]):
        raise ValueError("Invalid dimensions.")
    if box['label'] != 'polyp' or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Expected a nonempty in-bounds polyp rectangle.")
    vertices = [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]
    return "0 " + " ".join(f"{x/width:.6f} {y/height:.6f}" for x,y in vertices)


def partitions(records):
    train, val = train_test_split(records, test_size=0.2, random_state=42)
    if set(train) & set(val):
        raise ValueError("The same filename occurs in both splits.")
    return {'train': train, 'val': val}


def prepare(source, destination):
    annotations = json.loads((source/'bounding-boxes.json').read_text())
    records = {}
    for key, meta in annotations.items():
        name = key if key.endswith('.jpg') else key+'.jpg'
        if Path(name).name != name or '\\' in name or name in records:
            raise ValueError("Expected unique image basenames.")
        if not (source/'images'/name).is_file() or not meta.get('bbox'):
            raise ValueError("Missing image or boxes. Verify the private source.")
        records[name] = meta
    if len(records) != 1000:
        raise ValueError("The Colab run matched 1,000 images.")
    destination=destination.resolve()
    if destination.exists():
        raise FileExistsError("Choose a new output folder to avoid mixing runs.")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        root=Path(temp)/'dataset'
        for split, names in partitions(list(records)).items():
            images, labels = root/'images'/split, root/'labels'/split
            for folder in [images,labels]:
                folder.mkdir(parents=True)
            for name in names:
                meta = records[name]
                frame = cv2.imread(str(source/'images'/name))
                if frame is None or frame.shape[:2] != (meta["height"],meta["width"]):
                    raise ValueError("Image dimensions disagree with metadata.")
                rows=[rectangle(b,meta['width'],meta['height']) for b in meta['bbox']]
                if not cv2.imwrite(str(images/name), cv2.resize(frame,(640,640))):
                    raise OSError("Cannot write resized image.")
                (labels/Path(name).with_suffix('.txt')).write_text('\n'.join(rows))
        spec = dict(path=str(destination),train='images/train',val='images/val',names={0:'polyp'})
        (root/'dataset.yaml').write_text(yaml.safe_dump(spec))
        root.rename(destination)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    options=parser.parse_args()
    prepare(options.source,options.destination)
