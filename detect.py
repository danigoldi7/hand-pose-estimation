"""Record 8 seconds of webcam pose estimation.

uv run python detect.py --baseline   -> runs/pose/predict/failed_attempt.mp4
uv run python detect.py              -> runs/pose/predict/successful_attempt.mp4
"""
import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

BASE_WEIGHTS = "yolo26n-pose.pt"
BEST_WEIGHTS = "runs/pose/train/weights/best.pt"
OUT_DIR = Path("runs/pose/predict")


def record_inference_run(weights, output, seconds=8.0, show=True):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(weights)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open the webcam. Check the camera permission of the terminal.")

    frames, start = [], None
    try:
        while start is None or time.time() - start < seconds:
            ok, frame = cap.read()
            if not ok:
                break
            # predict() expects a BGR array, which is what OpenCV gives
            result = model.predict(frame, imgsz=640, device=device, conf=0.25, verbose=False)[0]
            if start is None:  # the first prediction also loads the model, so the clock starts after it
                start = time.time()
                continue
            frames.append(result.plot())
            if show:
                cv2.imshow("YOLO26 pose", frames[-1])
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()

    if not frames:
        raise RuntimeError("The webcam returned no frames.")
    fps = len(frames) / (time.time() - start)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
    print(f"Saved {output}: {len(frames)} frames at {fps:.1f} fps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="use the pretrained COCO model")
    parser.add_argument("--weights", default=BEST_WEIGHTS)
    args = parser.parse_args()
    if args.baseline:
        record_inference_run(BASE_WEIGHTS, OUT_DIR / "failed_attempt.mp4")
    elif Path(args.weights).exists():
        record_inference_run(args.weights, OUT_DIR / "successful_attempt.mp4")
    else:
        raise SystemExit(f"{args.weights} was not found. Train first, or use --baseline.")
