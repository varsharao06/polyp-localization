"""Keep only aggregate numeric summaries from the saved Colab training output."""
import argparse
import csv
import json
from pathlib import Path
import re

KEYS = [f"{kind}_{metric}" for kind in ["box", "rectangle"]
        for metric in ["precision", "recall", "map50", "map50_95"]]
LOSSES = ["box_loss", "seg_loss", "cls_loss", "dfl_loss", "sem_loss"]


def extract(notebook):
    cells = [c for c in notebook['cells'] if 'model.train(' in ''.join(c['source'])]
    if len(cells) != 1:
        raise ValueError("Select a notebook with one recorded training cell.")
    log = "\n".join("".join(o.get("text", [])) for o in cells[0].get("outputs", []))
    log = re.sub(r'\x1b\[[0-9;?]*[A-Za-z]', '', log)
    splits = {s:int(n) for s,n in re.findall(r'(train|val): Scanning [^\r\n]*? (\d+) images, 0 backgrounds, 0 corrupt:', log)}
    if splits != {"train":800,"val":200} or "Validating " not in log or "best.pt..." not in log:
        raise ValueError("The split or checkpoint does not match the recorded run.")
    losses, scores = [], []
    for line in log.splitlines():
        parts = line.split()
        if re.match(r'^\s*\d+/25\s+', line) and '640: 100%' in line:
            epoch = int(parts[0].split('/')[0])
            if epoch != len(losses)+1:
                raise ValueError("Unexpected epoch order.")
            losses.append(dict(epoch=epoch, **dict(zip(LOSSES,map(float,parts[2:7]),strict=True))))
        if parts[:3] == ["all","200","213"]:
            entry = dict(zip(KEYS,map(float,parts[3:]),strict=True))
            if not all(0 <= x <= 1 for x in entry.values()):
                raise ValueError("Invalid validation metrics.")
            scores.append(entry)
    if len(scores)!=26 or len(losses)!=25:
        raise ValueError("Expected 25 epochs plus checkpoint revalidation.")
    return [a | b for a,b in zip(losses,scores[:-1],strict=True)], {
        "evaluation":"best.pt revalidation on the same validation split",
        "training_images":splits['train'], "validation_images":splits['val'],
        "validation_instances":213, "mask_reference":"bounding box corners",
        **scores[-1]}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('notebook',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    rows, checkpoint = extract(json.loads(args.notebook.read_text()))
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'epochs.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (args.output/'checkpoint.json').write_text(json.dumps(checkpoint,indent=2)+'\n')
