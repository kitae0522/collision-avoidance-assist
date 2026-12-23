from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from detectors import (
    DETECTORS,
    MIN_SCORE,
    Detection,
    load_detections,
    load_detector_latency_ms,
)
from kitti import Box2D, KittiObject, is_clear_car, load_objects

MATCH_IOU = 0.5
IGNORED_KINDS = ("Car", "Van", "Truck", "Tram")
TARGET_RECALL = 0.95
SCORE_CANDIDATES = np.round(np.arange(MIN_SCORE, 0.96, 0.01), 2)


def area(box: Box2D) -> float:
    return max(box.right - box.left, 0) * max(box.bottom - box.top, 0)


def intersection(a: Box2D, b: Box2D) -> float:
    return area(
        Box2D(
            max(a.left, b.left),
            max(a.top, b.top),
            min(a.right, b.right),
            min(a.bottom, b.bottom),
        )
    )


def iou(a: Box2D, b: Box2D) -> float:
    overlap = intersection(a, b)
    return overlap / (area(a) + area(b) - overlap)


def match_cars(
    cars: list[KittiObject], detections: list[Detection]
) -> list[int | None]:
    matches: list[int | None] = [None] * len(cars)
    for d in sorted(range(len(detections)), key=lambda i: -detections[i].score):
        free = [c for c in range(len(cars)) if matches[c] is None]
        overlaps = [iou(cars[c].box, detections[d].box) for c in free]
        if overlaps and max(overlaps) >= MATCH_IOU:
            matches[free[int(np.argmax(overlaps))]] = d
    return matches


def is_false_positive(detection: Detection, objects: list[KittiObject]) -> bool:
    for obj in objects:
        if obj.kind in IGNORED_KINDS and iou(obj.box, detection.box) >= MATCH_IOU:
            return False
        if obj.kind == "DontCare" and intersection(
            obj.box, detection.box
        ) >= 0.5 * area(detection.box):
            return False
    return True


def count_frame(objects: list[KittiObject], detections: list[Detection]):
    cars = [obj for obj in objects if is_clear_car(obj)]
    matches = match_cars(cars, detections)
    matched = {d for d in matches if d is not None}
    found = len(matched)
    false_positives = sum(
        is_false_positive(detections[d], objects)
        for d in range(len(detections))
        if d not in matched
    )
    return found, len(cars) - found, false_positives


def detection_counts(
    name: str, frames: set[str], min_score: float
) -> tuple[int, int, int]:
    detections = load_detections(name, min_score)
    totals = np.zeros(3, dtype=int)
    for frame in frames:
        totals += count_frame(load_objects(frame), detections.get(frame, []))
    found, missed, false_positives = totals
    return int(found), int(missed), int(false_positives)


def choose_min_score(name: str, val_frames: set[str]) -> float:
    """The highest score threshold that still finds TARGET_RECALL of validation cars.

    Missing a car is the dangerous error for braking, so every detector gets the same
    miss budget. Precision cannot pick the threshold: KITTI leaves many partly hidden
    cars unlabeled, so a correct box on one of them counts as a false positive.
    """
    detections = load_detections(name, MIN_SCORE)
    cars = {f: [o for o in load_objects(f) if is_clear_car(o)] for f in val_frames}
    total = sum(len(c) for c in cars.values())
    for min_score in SCORE_CANDIDATES[::-1]:
        found = sum(
            sum(
                m is not None
                for m in match_cars(
                    c, [d for d in detections.get(f, []) if d.score >= min_score]
                )
            )
            for f, c in cars.items()
        )
        if found / total >= TARGET_RECALL:
            return float(min_score)
    return MIN_SCORE


@dataclass(frozen=True)
class DetectorBoxes:
    name: str
    min_score: float
    detections: dict[str, list[Detection]]
    latency_ms: dict[str, float]

    def in_frame(self, frame: str) -> list[Detection]:
        return self.detections.get(frame, [])


def load_detector_boxes(val_frames: set[str]) -> list[DetectorBoxes]:
    sources = []
    for name in DETECTORS:
        min_score = choose_min_score(name, val_frames)
        sources.append(
            DetectorBoxes(
                name,
                min_score,
                load_detections(name, min_score),
                load_detector_latency_ms(name),
            )
        )
    return sources


def estimates_for_cars(
    cars: list[KittiObject],
    detections: list[Detection],
    estimates: Sequence[float],
) -> list[float | None]:
    """Each car gets the estimate of the detection matched to it, or None if missed."""
    return [
        None if d is None else float(estimates[d]) for d in match_cars(cars, detections)
    ]
