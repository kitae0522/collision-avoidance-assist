import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kitti import TARGET_KINDS
from matching import detection_counts, load_detector_boxes
from safety_sim import Perception, available_results, load_perception
from splits import split_by_drive

ERROR_FIGURE = Path("figures/depth_error_by_distance.png")
DETECTION_FIGURE = Path("figures/detection_rate_by_distance.png")
BIN_EDGES_M = [0, 10, 20, 30, 40, 60, 80]
BIN_LABELS = [f"{lo}-{hi}" for lo, hi in itertools.pairwise(BIN_EDGES_M)]


def per_bin(perception: Perception, statistic) -> list[float]:
    bins = np.digitize(perception.true_distances_m, BIN_EDGES_M) - 1
    return [
        statistic(
            perception.relative_errors[bins == i],
            perception.true_distances_m[bins == i],
        )
        for i in range(len(BIN_LABELS))
    ]


def mean_absolute_error_m(errors: np.ndarray, true_m: np.ndarray) -> float:
    seen = ~np.isnan(errors)
    return float(np.abs(errors[seen] * true_m[seen]).mean()) if seen.any() else np.nan


def detection_rate(errors: np.ndarray, _true_m: np.ndarray) -> float:
    return float((~np.isnan(errors)).mean()) if len(errors) else np.nan


def print_table(perceptions: list[Perception]) -> None:
    print(
        f"{'result':<28} {'found %':>8} {'MAE m':>6} {'bias m':>7} "
        f"{'median ms':>10} {'p95 ms':>7}"
    )
    for p in perceptions:
        seen = ~np.isnan(p.relative_errors)
        error_m = p.relative_errors[seen] * p.true_distances_m[seen]
        latency_ms = p.latencies_s * 1000
        print(
            f"{p.name:<28} {seen.mean() * 100:8.1f} {np.abs(error_m).mean():6.2f} "
            f"{error_m.mean():+7.2f} {np.median(latency_ms):10.0f} "
            f"{np.percentile(latency_ms, 95):7.0f}"
        )


def print_detectors() -> None:
    split = split_by_drive()
    print(
        f"\n{'detector':<12} {'kind':<11} {'min score':>9} {'recall %':>9} "
        f"{'precision %':>12}"
    )
    for source in load_detector_boxes(split.val):
        for kind in TARGET_KINDS:
            found, missed, false_positives = detection_counts(
                source.detections, split.test, kind
            )
            print(
                f"{source.name:<12} {kind:<11} {source.min_scores[kind]:9.2f} "
                f"{found / (found + missed) * 100:9.1f} "
                f"{found / (found + false_positives) * 100:12.1f}"
            )


def plot_bins(
    by_kind: dict[str, list[Perception]],
    statistic,
    path: Path,
    ylabel: str,
    title: str,
    label=lambda name: name,
):
    fig, axes = plt.subplots(1, len(by_kind), figsize=(14, 5), dpi=150, sharey=True)
    for ax, (kind, perceptions) in zip(axes, by_kind.items()):
        for p in perceptions:
            ax.plot(BIN_LABELS, per_bin(p, statistic), marker="o", label=label(p.name))
        ax.set_title(f"{kind}: {title}")
        ax.set_xlabel("True distance (m)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel(ylabel)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    print(f"saved {path}")


def main() -> None:
    by_kind = {
        kind: [load_perception(name, kind) for name in available_results()]
        for kind in TARGET_KINDS
    }
    for kind, perceptions in by_kind.items():
        print(f"\n== {kind}")
        print_table(perceptions)
    print_detectors()

    plot_bins(
        {k: [p for p in ps if "@" not in p.name] for k, ps in by_kind.items()},
        mean_absolute_error_m,
        ERROR_FIGURE,
        "Mean absolute error (m)",
        "distance error, ground-truth boxes",
    )
    plot_bins(
        {
            k: [p for p in ps if p.name.startswith("own_geometry@")]
            for k, ps in by_kind.items()
        },
        detection_rate,
        DETECTION_FIGURE,
        "Share found",
        "share each detector finds",
        label=lambda name: name.split("@")[1],
    )


if __name__ == "__main__":
    main()
