import argparse
import csv
import random
import time
from pathlib import Path

from PIL import Image

from depth_baseline import MODELS, DepthModel, box_distance_m
from kitti import frame_ids, image_path, is_clear_car, load_objects

RESULTS = Path("results")
SEED = 0


def sample_frames(count: int) -> list[str]:
    frames = [f for f in frame_ids() if any(map(is_clear_car, load_objects(f)))]
    return sorted(random.Random(SEED).sample(frames, count))


def evaluate(size: str, frames: list[str]) -> None:
    model = DepthModel(size)
    model.predict(Image.open(image_path(frames[0])).convert("RGB"))

    RESULTS.mkdir(exist_ok=True)
    with (
        open(RESULTS / f"depth_{size}_cars.csv", "w", newline="") as cars_file,
        open(RESULTS / f"depth_{size}_latency.csv", "w", newline="") as latency_file,
    ):
        cars = csv.writer(cars_file)
        latency = csv.writer(latency_file)
        cars.writerow(["frame", "true_m", "estimated_m", "length_m", "occluded"])
        latency.writerow(["frame", "latency_ms"])

        for i, frame in enumerate(frames, 1):
            image = Image.open(image_path(frame)).convert("RGB")
            start = time.perf_counter()
            depth_map = model.predict(image)
            latency.writerow([frame, f"{(time.perf_counter() - start) * 1000:.1f}"])

            for obj in filter(is_clear_car, load_objects(frame)):
                estimated = box_distance_m(depth_map, obj.box)
                cars.writerow(
                    [
                        frame,
                        obj.distance_m,
                        f"{estimated:.3f}",
                        obj.length_m,
                        obj.occluded,
                    ]
                )
            if i % 50 == 0:
                print(f"{size}: {i}/{len(frames)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=500)
    parser.add_argument("--sizes", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()

    frames = sample_frames(args.frames)
    for size in args.sizes:
        evaluate(size, frames)


if __name__ == "__main__":
    main()
