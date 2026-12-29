"""Local training and aggregate video checks using private files only."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def frame_flags(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return {
        'brightness_or_sharpness': bool(cv2.Laplacian(gray,cv2.CV_64F).var() < 50
                                        or gray.mean() < 30 or gray.mean() > 220),
        'blue_range': bool((cv2.inRange(hsv,(90,50,50),(130,255,255))>0).mean() > 0.15),
        'yellow_brown_range': bool((cv2.inRange(hsv,(10,80,50),(30,255,255))>0).mean() > 0.18)
    }


def summarize_video(model, video):
    cap=cv2.VideoCapture(str(video))
    totals=dict(frames=0,frames_with_boxes=0,brightness_or_sharpness=0,
                blue_range=0,yellow_brown_range=0)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open the local video.")
        while True:
            ok,frame=cap.read()
            if not ok:
                break
            result=model.predict(source=frame,conf=0.35,save=False,verbose=False)[0]
            totals["frames"]+=1
            totals["frames_with_boxes"]+=int(result.boxes is not None and len(result.boxes)>0)
            for k,v in frame_flags(frame).items():
                totals[k]+=int(v)
    finally:
        cap.release()
    if not totals["frames"]:
        raise ValueError("No frames decoded.")
    return totals


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train','video'])
    parser.add_argument('source',type=Path,help='Private dataset YAML or video file')
    parser.add_argument('weights',type=Path,help='Trusted local model file')
    parser.add_argument('--device',default='0')
    args=parser.parse_args()
    if not args.weights.is_file() or not args.source.is_file():
        parser.error('Both input and model must be local files.')
    from ultralytics import YOLO
    model=YOLO(str(args.weights.resolve()))
    if args.action=='train':
        model.train(data=str(args.source.resolve()), epochs=25, imgsz=640, batch=16,
                    device=args.device, seed=0, optimizer='auto', project=str(Path('runs').resolve()),
                    name='localization',plots=False)
    else:
        print(summarize_video(model,args.source))


if __name__=="__main__":
    main()
