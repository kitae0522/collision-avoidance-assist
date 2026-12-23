from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from safety_sim import (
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


def main() -> None:
    perceptions = [load_perception(name) for name in available_results()]
    for p in perceptions:
        print(f"{p.name}: worst delay {p.worst_delay_s * 1000:.0f} ms")
    plot_approach(perceptions, np.random.default_rng(0))
    plot_cut_in(perceptions, np.random.default_rng(0))


if __name__ == "__main__":
    main()
