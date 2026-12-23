import argparse
import time
from contextlib import ExitStack

from PIL import Image

from depth_baseline import MODELS, DepthModel, box_distance_m
from kitti import image_path, is_target, load_objects
from matching import DetectorBoxes, estimates_for_targets, load_detector_boxes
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

            targets = [obj for obj in load_objects(frame) if is_target(obj)]
            truth_boxes.add(
                frame,
                depth_ms,
                targets,
                [box_distance_m(depth_map, t.box) for t in targets],
            )
            for source, writer in zip(sources, detector_boxes):
                detections = source.in_frame(frame)
                writer.add(
                    frame,
                    source.latency_ms[frame] + depth_ms,
                    targets,
                    estimates_for_targets(
                        targets,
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
