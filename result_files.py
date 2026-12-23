import csv
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from kitti import KittiObject

RESULTS = Path("results")


class ResultRows:
    def __init__(self, targets, latency):
        self.targets = targets
        self.latency = latency

    def add(
        self,
        frame: str,
        latency_ms: float,
        targets: list[KittiObject],
        estimated_m: list[float | None],
    ) -> None:
        """Write one frame. A target the detector missed has the estimate None."""
        self.latency.writerow([frame, f"{latency_ms:.2f}"])
        for target, estimate in zip(targets, estimated_m, strict=True):
            self.targets.writerow(
                [
                    frame,
                    target.kind,
                    target.distance_m,
                    "" if estimate is None else f"{estimate:.3f}",
                ]
            )


@contextmanager
def result_writer(name: str) -> Iterator[ResultRows]:
    RESULTS.mkdir(exist_ok=True)
    with (
        open(RESULTS / f"{name}_targets.csv", "w", newline="") as targets_file,
        open(RESULTS / f"{name}_latency.csv", "w", newline="") as latency_file,
    ):
        targets, latency = csv.writer(targets_file), csv.writer(latency_file)
        targets.writerow(["frame", "kind", "true_m", "estimated_m"])
        latency.writerow(["frame", "latency_ms"])
        yield ResultRows(targets, latency)
