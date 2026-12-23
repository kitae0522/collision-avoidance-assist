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
from kitti import TARGET_KINDS, Box2D, KittiObject, is_target, load_objects

MATCH_IOU = 0.5
# Labels a detection may overlap without being a false positive, by detection kind
LABELS_THAT_EXCUSE = {
    "Car": ("Car", "Van", "Truck", "Tram"),
    "Pedestrian": ("Pedestrian", "Person_sitting", "Cyclist"),
}
KEPT_SHARE = 0.95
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


def match_targets(
    targets: list[KittiObject], detections: list[Detection]
) -> list[int | None]:
    """For each target, the index of its detection, or None if it was missed.

    The most confident detection picks first, among unmatched targets of its own kind
    that it overlaps by at least MATCH_IOU.
    """
    matches: list[int | None] = [None] * len(targets)
    for d in sorted(range(len(detections)), key=lambda i: -detections[i].score):
        free = [
            t
            for t in range(len(targets))
            if matches[t] is None and targets[t].kind == detections[d].kind
        ]
        overlaps = [iou(targets[t].box, detections[d].box) for t in free]
        if overlaps and max(overlaps) >= MATCH_IOU:
            matches[free[int(np.argmax(overlaps))]] = d
    return matches


def is_false_positive(detection: Detection, objects: list[KittiObject]) -> bool:
    for obj in objects:
        if (
            obj.kind in LABELS_THAT_EXCUSE[detection.kind]
            and iou(obj.box, detection.box) >= MATCH_IOU
        ):
            return False
        if obj.kind == "DontCare" and intersection(
            obj.box, detection.box
        ) >= 0.5 * area(detection.box):
            return False
    return True


def count_frame(
    objects: list[KittiObject], detections: list[Detection], kind: str
) -> tuple[int, int, int]:
    targets = [o for o in objects if is_target(o) and o.kind == kind]
    detections = [d for d in detections if d.kind == kind]
    matched = {d for d in match_targets(targets, detections) if d is not None}
    false_positives = sum(
        is_false_positive(detections[d], objects)
        for d in range(len(detections))
        if d not in matched
    )
    return len(matched), len(targets) - len(matched), false_positives


def detection_counts(
    detections: dict[str, list[Detection]], frames: set[str], kind: str
) -> tuple[int, int, int]:
    """Found, missed and false-positive counts for one kind over the given frames."""
    totals = np.zeros(3, dtype=int)
    for frame in frames:
        totals += count_frame(load_objects(frame), detections.get(frame, []), kind)
    found, missed, false_positives = totals
    return int(found), int(missed), int(false_positives)


def choose_min_score(name: str, kind: str, val_frames: set[str]) -> float:
    """The highest score threshold that keeps KEPT_SHARE of the validation targets
    the detector finds at its lowest threshold.

    Missing a car or pedestrian is the dangerous error for braking, so every detector
    gets the same miss budget, relative to what it can find at all: some detectors
    never reach a fixed recall such as 95% on pedestrians. Precision cannot pick the
    threshold: KITTI leaves many partly hidden objects unlabeled, so a correct box on
    one counts as a false positive.
    """
    detections = load_detections(name, MIN_SCORE)
    targets = {
        f: [o for o in load_objects(f) if is_target(o) and o.kind == kind]
        for f in val_frames
    }

    def found_at(min_score: float) -> int:
        found = 0
        for frame, in_frame in targets.items():
            kept = [
                d
                for d in detections.get(frame, [])
                if d.kind == kind and d.score >= min_score
            ]
            found += sum(m is not None for m in match_targets(in_frame, kept))
        return found

    target = KEPT_SHARE * found_at(MIN_SCORE)
    for min_score in SCORE_CANDIDATES[::-1]:
        if found_at(min_score) >= target:
            return float(min_score)
    return MIN_SCORE


@dataclass(frozen=True)
class DetectorBoxes:
    """One detector's boxes on validation and test frames, above its thresholds."""

    name: str
    min_scores: dict[str, float]
    detections: dict[str, list[Detection]]
    latency_ms: dict[str, float]

    def in_frame(self, frame: str) -> list[Detection]:
        return self.detections.get(frame, [])


def load_detector_boxes(val_frames: set[str]) -> list[DetectorBoxes]:
    sources = []
    for name in DETECTORS:
        min_scores = {k: choose_min_score(name, k, val_frames) for k in TARGET_KINDS}
        detections = {
            frame: [d for d in found if d.score >= min_scores[d.kind]]
            for frame, found in load_detections(name, MIN_SCORE).items()
        }
        sources.append(
            DetectorBoxes(name, min_scores, detections, load_detector_latency_ms(name))
        )
    return sources


def estimates_for_targets(
    targets: list[KittiObject],
    detections: list[Detection],
    estimates: Sequence[float],
) -> list[float | None]:
    """Each target gets the estimate of its matched detection, or None if missed."""
    return [
        None if d is None else float(estimates[d])
        for d in match_targets(targets, detections)
    ]
