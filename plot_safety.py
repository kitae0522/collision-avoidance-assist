from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from safety_sim import (
    BOX_SOURCES,
    DISTANCE_MODELS,
    available_results,
    brake_threshold_m,
    load_perception,
    simulate_impacts,
)

TRIALS = 20000
FAR_START_M = 300
KITTI_MAX_LABEL_M = 80
APPROACH_FIGURE = Path("figures/safety_approach.png")
CUT_IN_FIGURE = Path("figures/safety_cut_in.png")
DETECTOR_FIGURE = Path("figures/safety_with_detectors.png")
SAFE_COLLISION_RATE = 0.05


def plot_approach(perceptions, rng) -> None:
    speeds_kmph = np.arange(20, 121, 10)
    fig, (rate_ax, brake_ax) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    for p in perceptions:
        rates = [
            (simulate_impacts(p, v, FAR_START_M, TRIALS, rng) > 0).mean() * 100
            for v in speeds_kmph
        ]
        thresholds = [brake_threshold_m(p, v) for v in speeds_kmph]
        rate_ax.plot(speeds_kmph, rates, marker="o", label=p.name)
        brake_ax.plot(speeds_kmph, thresholds, marker="o", label=p.name)

    rate_ax.set_title("A. Approaching a stopped car: collision rate")
    rate_ax.set_xlabel("Speed (km/h)")
    rate_ax.set_ylabel("Collision rate (%)")
    rate_ax.set_ylim(bottom=0)

    brake_ax.axhspan(KITTI_MAX_LABEL_M, 200, color="gray", alpha=0.15)
    brake_ax.text(22, KITTI_MAX_LABEL_M + 4, "beyond KITTI labels", color="gray")
    brake_ax.set_title("A. Distance where braking must start")
    brake_ax.set_xlabel("Speed (km/h)")
    brake_ax.set_ylabel("Brake threshold (m)")
    brake_ax.set_ylim(0, 200)

    for ax in (rate_ax, brake_ax):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.savefig(APPROACH_FIGURE, bbox_inches="tight")
    print(f"saved {APPROACH_FIGURE}")


def plot_cut_in(perceptions, rng) -> None:
    cut_in_m = np.arange(5, 81, 2.5)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150, sharey=True)

    for ax, speed_kmph in zip(axes, (50, 80)):
        for p in perceptions:
            rates = [
                (simulate_impacts(p, speed_kmph, d, TRIALS, rng) > 0).mean() * 100
                for d in cut_in_m
            ]
            ax.plot(cut_in_m, rates, label=p.name)
        ax.set_title(f"B. Car cuts in ahead at {speed_kmph} km/h")
        ax.set_xlabel("Distance when the car cuts in (m)")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Collision rate (%)")
    fig.savefig(CUT_IN_FIGURE, bbox_inches="tight")
    print(f"saved {CUT_IN_FIGURE}")


def shortest_safe_cut_in_m(perception, speed_kmph: float, rng) -> float:
    for distance_m in np.arange(5, 120.5, 0.5):
        impacts = simulate_impacts(perception, speed_kmph, distance_m, TRIALS, rng)
        if (impacts > 0).mean() < SAFE_COLLISION_RATE:
            return float(distance_m)
    return np.nan


def plot_with_detectors(perceptions, rng, speed_kmph: float = 50) -> None:
    by_name = {p.name: p for p in perceptions}
    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=150)
    width = 0.8 / len(BOX_SOURCES)
    print(f"\nshortest cut-in with <5% collisions at {speed_kmph} km/h (m)")
    for i, source in enumerate(BOX_SOURCES):
        distances = [
            shortest_safe_cut_in_m(by_name[m + source], speed_kmph, rng)
            if m + source in by_name
            else np.nan
            for m in DISTANCE_MODELS
        ]
        print(source or "@ground_truth", " ".join(f"{d:6.1f}" for d in distances))
        positions = np.arange(len(DISTANCE_MODELS)) + (i - 1.5) * width
        bars = ax.bar(
            positions,
            distances,
            width,
            label=source.lstrip("@") or "ground-truth boxes",
        )
        for x, d in zip(positions, distances):
            if np.isnan(d):
                ax.text(
                    x,
                    1,
                    "never",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    color=bars.patches[0].get_facecolor(),
                    fontsize=8,
                )
    ax.set_xticks(range(len(DISTANCE_MODELS)), DISTANCE_MODELS)
    ax.set_ylabel("Shortest safe cut-in distance (m)\n(never = not safe within 120 m)")
    ax.set_title(
        f"B. Shortest cut-in a car survives at {speed_kmph} km/h "
        f"(collision rate under {SAFE_COLLISION_RATE:.0%}), lower is better"
    )
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.savefig(DETECTOR_FIGURE, bbox_inches="tight")
    print(f"saved {DETECTOR_FIGURE}")


def main() -> None:
    perceptions = [load_perception(name) for name in available_results()]
    for p in perceptions:
        print(f"{p.name}: worst delay {p.worst_delay_s * 1000:.0f} ms")
    truth_boxes = [p for p in perceptions if "@" not in p.name]
    plot_approach(truth_boxes, np.random.default_rng(0))
    plot_cut_in(truth_boxes, np.random.default_rng(0))
    plot_with_detectors(perceptions, np.random.default_rng(0))


if __name__ == "__main__":
    main()
