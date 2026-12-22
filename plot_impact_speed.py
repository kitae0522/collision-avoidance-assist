from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from impact_speed import get_impact_speed
from stopping_distance import get_stopping_distance

DELAYS_MS = [50, 100, 300]
OUTPUT = Path("figures/impact_speed.png")


def main() -> None:
    speeds_kmph = np.linspace(0, 120, 121)
    obstacle_distances_m = get_stopping_distance(speeds_kmph, 0)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for delay_ms in DELAYS_MS:
        impact_kmph = get_impact_speed(
            speeds_kmph, obstacle_distances_m, delay_ms / 1000
        )
        ax.plot(speeds_kmph, impact_kmph, label=f"delay {delay_ms} ms")

    ax.set_xlabel("Speed (km/h)")
    ax.set_ylabel("Impact speed (km/h)")
    ax.set_title(
        "Impact speed when the obstacle sits at the zero-delay stopping distance"
    )
    ax.set_xlim(0, 120)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()

    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
