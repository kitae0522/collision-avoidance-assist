import argparse
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from kitti import Box2D, image_path, is_clear_car, load_objects

MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
}
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class DepthModel:
    def __init__(self, size: str):
        self.processor = AutoImageProcessor.from_pretrained(MODELS[size])
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(MODELS[size]).to(DEVICE).eval()
        )

    @torch.no_grad()
    def predict(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(DEVICE)
        depth = self.model(**inputs).predicted_depth
        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1),
            size=image.size[::-1],
            mode="bilinear",
            align_corners=False,
        )
        return depth.squeeze().cpu().numpy()


def box_distance_m(depth_map: np.ndarray, box: Box2D) -> float:
    width, height = box.right - box.left, box.bottom - box.top
    center = depth_map[
        int(box.top + height * 0.25) : int(box.bottom - height * 0.25),
        int(box.left + width * 0.25) : int(box.right - width * 0.25),
    ]
    return float(np.median(center))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frame_id", nargs="?", default="000008")
    parser.add_argument("--size", choices=MODELS, default="small")
    args = parser.parse_args()

    model = DepthModel(args.size)
    image = Image.open(image_path(args.frame_id)).convert("RGB")

    model.predict(image)
    start = time.perf_counter()
    depth_map = model.predict(image)
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(
        f"frame {args.frame_id}, model {args.size}, inference {elapsed_ms:.0f} ms on {DEVICE}"
    )
    print(f"{'true (m)':>9} {'estimated (m)':>14} {'error (m)':>10}")
    for obj in filter(is_clear_car, load_objects(args.frame_id)):
        estimated = box_distance_m(depth_map, obj.box)
        print(
            f"{obj.distance_m:9.1f} {estimated:14.1f} {estimated - obj.distance_m:+10.1f}"
        )


if __name__ == "__main__":
    main()
