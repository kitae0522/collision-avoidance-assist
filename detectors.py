import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import detection
from torchvision.transforms.functional import to_tensor
from ultralytics import RTDETR, YOLO, settings

from kitti import Box2D, image_path
from splits import split_by_drive

settings.update({"sync": False})

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CHECKPOINTS = Path("checkpoints")
RESULTS = Path("results")
# COCO class the detector reports -> KITTI kind it stands for
TARGET_CLASSES = {"car": "Car", "truck": "Car", "bus": "Car", "person": "Pedestrian"}
MIN_SCORE = 0.05


@dataclass(frozen=True)
class Detection:
    box: Box2D
    score: float
    kind: str


class FasterRCNN:
    def __init__(self):
        weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        self.categories = weights.meta["categories"]
        self.model = detection.fasterrcnn_resnet50_fpn_v2(
            weights=weights, box_score_thresh=MIN_SCORE
        )
        self.model.to(DEVICE).eval()

    @torch.no_grad()
    def detect(self, image: Image.Image) -> list[Detection]:
        output = self.model([to_tensor(image).to(DEVICE)])[0]
        return [
            Detection(Box2D(*box), score, self.categories[label])
            for box, score, label in zip(
                output["boxes"].tolist(),
                output["scores"].tolist(),
                output["labels"].tolist(),
            )
        ]


class Ultralytics:
    def __init__(self, model):
        self.model = model

    def detect(self, image: Image.Image) -> list[Detection]:
        result = self.model.predict(image, conf=MIN_SCORE, device=DEVICE, verbose=False)
        boxes = result[0].boxes
        return [
            Detection(Box2D(*box), score, result[0].names[int(label)])
            for box, score, label in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
            )
        ]


DETECTORS = {
    "faster_rcnn": FasterRCNN,
    "yolo11": lambda: Ultralytics(YOLO(CHECKPOINTS / "yolo11s.pt")),
    "rtdetr": lambda: Ultralytics(RTDETR(CHECKPOINTS / "rtdetr-l.pt")),
}


def detect_targets(detector, image: Image.Image) -> list[Detection]:
    """Detections of cars and pedestrians, with `kind` given as the KITTI kind."""
    return [
        Detection(d.box, d.score, TARGET_CLASSES[d.kind])
        for d in detector.detect(image)
        if d.kind in TARGET_CLASSES
    ]


def detections_path(name: str) -> Path:
    return RESULTS / f"detections_{name}.csv"


def detector_latency_path(name: str) -> Path:
    return RESULTS / f"detector_{name}_latency.csv"


def run_detector(name: str, frames: list[str]) -> None:
    CHECKPOINTS.mkdir(exist_ok=True)
    detector = DETECTORS[name]()
    with (
        open(detections_path(name), "w", newline="") as detections_file,
        open(detector_latency_path(name), "w", newline="") as latency_file,
    ):
        detections, latency = csv.writer(detections_file), csv.writer(latency_file)
        detections.writerow(
            ["frame", "left", "top", "right", "bottom", "score", "kind"]
        )
        latency.writerow(["frame", "latency_ms"])
        for i, frame in enumerate([frames[0], *frames]):
            image = Image.open(image_path(frame)).convert("RGB")
            start = time.perf_counter()
            found = detect_targets(detector, image)
            elapsed_ms = (time.perf_counter() - start) * 1000
            if i == 0:
                continue
            latency.writerow([frame, f"{elapsed_ms:.2f}"])
            for d in found:
                b = d.box
                detections.writerow(
                    [frame, *(f"{v:.1f}" for v in (b.left, b.top, b.right, b.bottom))]
                    + [f"{d.score:.4f}", d.kind]
                )
            if i % 200 == 0:
                print(f"{name}: {i}/{len(frames)}", flush=True)


def load_detections(name: str, min_score: float) -> dict[str, list[Detection]]:
    by_frame: dict[str, list[Detection]] = {}
    with open(detections_path(name)) as f:
        for row in csv.DictReader(f):
            if float(row["score"]) < min_score:
                continue
            box = Box2D(*(float(row[k]) for k in ("left", "top", "right", "bottom")))
            by_frame.setdefault(row["frame"], []).append(
                Detection(box, float(row["score"]), row["kind"])
            )
    return by_frame


def load_detector_latency_ms(name: str) -> dict[str, float]:
    with open(detector_latency_path(name)) as f:
        return {row["frame"]: float(row["latency_ms"]) for row in csv.DictReader(f)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--names", nargs="+", choices=list(DETECTORS), default=list(DETECTORS)
    )
    args = parser.parse_args()

    split = split_by_drive()
    frames = sorted(split.val | split.test)
    RESULTS.mkdir(exist_ok=True)
    for name in args.names:
        start = time.perf_counter()
        run_detector(name, frames)
        latency_ms = np.array(list(load_detector_latency_ms(name).values()))
        print(
            f"{name}: {(time.perf_counter() - start) / 60:.1f} min, "
            f"median {np.median(latency_ms):.0f} ms, p95 {np.percentile(latency_ms, 95):.0f} ms"
        )


if __name__ == "__main__":
    main()
