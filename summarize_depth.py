import csv
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from safety_sim import available_results

RESULTS = Path("results")
FIGURE = Path("figures/depth_error_by_distance.png")
BIN_EDGES_M = [0, 10, 20, 30, 40, 60, 80]


def read_columns(path: Path) -> dict[str, np.ndarray]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {
        key: np.array([row[key] for row in rows], dtype=float)
        for key in rows[0]
        if key != "frame"
    }


def main() -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    bin_labels = [f"{lo}-{hi}" for lo, hi in itertools.pairwise(BIN_EDGES_M)]

    for name in available_results():
        cars = read_columns(RESULTS / f"{name}_cars.csv")
        latency_ms = read_columns(RESULTS / f"{name}_latency.csv")["latency_ms"]
        error_m = cars["estimated_m"] - cars["true_m"]
        bins = np.digitize(cars["true_m"], BIN_EDGES_M) - 1

        print(f"\n== {name}: {len(error_m)} cars")
        print(
            f"latency ms: median {np.median(latency_ms):.0f}, "
            f"p95 {np.percentile(latency_ms, 95):.0f}, max {latency_ms.max():.0f}"
        )
        print(
            f"all cars: MAE {np.abs(error_m).mean():.2f} m, bias {error_m.mean():+.2f} m"
        )
        print(
            f"{'range (m)':>10} {'cars':>5} {'MAE (m)':>8} {'bias (m)':>9} {'rel %':>6}"
        )

        maes = []
        for i, label in enumerate(bin_labels):
            in_bin = bins == i
            if not in_bin.any():
                maes.append(np.nan)
                continue
            mae = np.abs(error_m[in_bin]).mean()
            rel = (np.abs(error_m[in_bin]) / cars["true_m"][in_bin]).mean() * 100
            maes.append(mae)
            print(
                f"{label:>10} {in_bin.sum():5d} {mae:8.2f} "
                f"{error_m[in_bin].mean():+9.2f} {rel:6.1f}"
            )

        ax.plot(
            bin_labels,
            maes,
            marker="o",
            label=f"{name} (median {np.median(latency_ms):.0f} ms)",
        )

    ax.set_xlabel("True distance (m)")
    ax.set_ylabel("Mean absolute error (m)")
    ax.set_title("Distance error on KITTI cars (held-out drives)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, bbox_inches="tight")
    print(f"\nsaved {FIGURE}")


if __name__ == "__main__":
    main()
