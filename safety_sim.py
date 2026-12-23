import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from impact_speed import get_impact_speed

RESULTS = Path("results")
DECEL_MPS2 = 7.0
NEAREST_CARS = 200
MARGIN_PERCENTILE = 99
DISTANCE_MODELS = [
    "depth_small",
    "depth_base",
    "depth_large",
    "own_geometry",
    "own_mobilenet",
    "own_resnet18",
    "own_resnet50",
]
BOX_SOURCES = ["", "@faster_rcnn", "@yolo11", "@rtdetr"]
RESULT_NAMES = [model + source for source in BOX_SOURCES for model in DISTANCE_MODELS]


@dataclass(frozen=True)
class Perception:
    name: str
    true_distances_m: np.ndarray
    relative_errors: np.ndarray  # NaN where the detector missed the car
    latencies_s: np.ndarray

    @property
    def worst_delay_s(self) -> float:
        return 2 * float(np.percentile(self.latencies_s, 95))


def available_results() -> list[str]:
    return [n for n in RESULT_NAMES if (RESULTS / f"{n}_targets.csv").exists()]


def load_perception(name: str, kind: str = "Car") -> Perception:
    with open(RESULTS / f"{name}_targets.csv") as f:
        rows = [row for row in csv.DictReader(f) if row["kind"] == kind]
    with open(RESULTS / f"{name}_latency.csv") as f:
        latencies_ms = [float(row["latency_ms"]) for row in csv.DictReader(f)]
    true_m = np.array([float(r["true_m"]) for r in rows])
    estimated_m = np.array([float(r["estimated_m"] or "nan") for r in rows])
    return Perception(
        name=name,
        true_distances_m=true_m,
        relative_errors=(estimated_m - true_m) / true_m,
        latencies_s=np.array(latencies_ms) / 1000,
    )


def trigger_distance_m(speed_kmph: float, worst_delay_s: float) -> float:
    speed_mps = speed_kmph / 3.6
    return speed_mps * worst_delay_s + speed_mps**2 / (2 * DECEL_MPS2)


def errors_with_misses_near(perception: Perception, distance_m: float) -> np.ndarray:
    nearest = np.argsort(np.abs(perception.true_distances_m - distance_m))
    return perception.relative_errors[nearest[:NEAREST_CARS]]


def errors_near(perception: Perception, distance_m: float) -> np.ndarray:
    errors = errors_with_misses_near(perception, distance_m)
    return errors[~np.isnan(errors)]


def detection_rate_near(perception: Perception, distance_m: float) -> float:
    return float((~np.isnan(errors_with_misses_near(perception, distance_m))).mean())


def brake_threshold_m(perception: Perception, speed_kmph: float) -> float:
    trigger_m = trigger_distance_m(speed_kmph, perception.worst_delay_s)
    overestimate = max(
        float(np.percentile(errors_near(perception, trigger_m), MARGIN_PERCENTILE)), 0
    )
    return trigger_m * (1 + overestimate)


def simulate_impacts(
    perception: Perception,
    speed_kmph: float,
    start_distance_m: float,
    trials: int,
    rng: np.random.Generator,
) -> np.ndarray:
    speed_mps = speed_kmph / 3.6
    trigger_m = trigger_distance_m(speed_kmph, perception.worst_delay_s)
    threshold_m = brake_threshold_m(perception, speed_kmph)

    latency_s = rng.choice(perception.latencies_s, trials)
    near_m = min(start_distance_m, trigger_m)
    relative_error = rng.choice(errors_near(perception, near_m), trials)
    detection_rate = max(detection_rate_near(perception, near_m), 1e-6)
    missed_frames = rng.geometric(detection_rate, trials) - 1
    first_frame_phase = rng.random(trials)

    frame_step_m = speed_mps * latency_s
    frames_until_trigger = (
        np.ceil(
            (start_distance_m - threshold_m / (1 + relative_error)) / frame_step_m
            - first_frame_phase
        ).clip(min=0)
        + missed_frames
    )
    capture_distance_m = start_distance_m - frame_step_m * (
        first_frame_phase + frames_until_trigger
    )
    return get_impact_speed(speed_kmph, capture_distance_m, latency_s, DECEL_MPS2)
