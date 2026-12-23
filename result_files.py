import csv
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

RESULTS = Path("results")


class ResultRows:
    def __init__(self, cars, latency):
        self.cars = cars
        self.latency = latency

    def add(
        self,
        frame: str,
        latency_ms: float,
        true_m: list[float],
        estimated_m: list[float | None],
    ) -> None:
        """Write one frame. A car the detector missed has the estimate None."""
        self.latency.writerow([frame, f"{latency_ms:.2f}"])
        for truth, estimate in zip(true_m, estimated_m, strict=True):
            self.cars.writerow(
                [frame, truth, "" if estimate is None else f"{estimate:.3f}"]
            )


@contextmanager
def result_writer(name: str) -> Iterator[ResultRows]:
    RESULTS.mkdir(exist_ok=True)
    with (
        open(RESULTS / f"{name}_cars.csv", "w", newline="") as cars_file,
        open(RESULTS / f"{name}_latency.csv", "w", newline="") as latency_file,
    ):
        cars, latency = csv.writer(cars_file), csv.writer(latency_file)
        cars.writerow(["frame", "true_m", "estimated_m"])
        latency.writerow(["frame", "latency_ms"])
        yield ResultRows(cars, latency)
