import argparse
import time
from contextlib import ExitStack

from PIL import Image

from depth_baseline import MODELS, DepthModel, box_distance_m
from kitti import image_path, is_clear_car, load_objects
from matching import DetectorBoxes, estimates_for_cars, load_detector_boxes
from result_files import result_writer
from splits import split_by_drive


def evaluate(size: str, frames: list[str], sources: list[DetectorBoxes]) -> None:
    model = DepthModel(size)
    model.predict(Image.open(image_path(frames[0])).convert("RGB"))

    with ExitStack() as stack:
        truth_boxes = stack.enter_context(result_writer(f"depth_{size}"))
        detector_boxes = [
            stack.enter_context(result_writer(f"depth_{size}@{s.name}"))
            for s in sources
        ]
        for i, frame in enumerate(frames, 1):
            image = Image.open(image_path(frame)).convert("RGB")
            start = time.perf_counter()
            depth_map = model.predict(image)
            depth_ms = (time.perf_counter() - start) * 1000

            cars = [obj for obj in load_objects(frame) if is_clear_car(obj)]
            true_m = [car.distance_m for car in cars]
            truth_boxes.add(
                frame,
                depth_ms,
                true_m,
                [box_distance_m(depth_map, car.box) for car in cars],
            )
            for source, writer in zip(sources, detector_boxes):
                detections = source.in_frame(frame)
                writer.add(
                    frame,
                    source.latency_ms[frame] + depth_ms,
                    true_m,
                    estimates_for_cars(
                        cars,
                        detections,
                        [box_distance_m(depth_map, d.box) for d in detections],
                    ),
                )
            if i % 50 == 0:
                print(f"{size}: {i}/{len(frames)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()

    split = split_by_drive()
    sources = load_detector_boxes(split.val)
    frames = sorted(split.test)
    for size in args.sizes:
        evaluate(size, frames, sources)


if __name__ == "__main__":
    main()
