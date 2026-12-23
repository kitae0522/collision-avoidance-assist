from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from kitti import Box2D, frame_ids, image_path, is_clear_car, load_objects
from splits import split_by_drive

CROP_SIZE = 96
CACHE = Path("data/cache/cars.npz")


@dataclass(frozen=True)
class CarSet:
    frames: np.ndarray
    crops: np.ndarray
    geometry: np.ndarray
    distances_m: np.ndarray

    def subset(self, frame_ids: set[str]) -> "CarSet":
        mask = np.isin(self.frames, sorted(frame_ids))
        return CarSet(
            self.frames[mask],
            self.crops[mask],
            self.geometry[mask],
            self.distances_m[mask],
        )


def crop_car(image: Image.Image, box: Box2D) -> np.ndarray:
    crop = image.crop((box.left, box.top, box.right, box.bottom))
    return np.asarray(crop.resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR))


def box_geometry(box: Box2D, image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    return np.array(
        [
            box.left / width,
            box.top / height,
            box.right / width,
            box.bottom / height,
            (box.right - box.left) / width,
            (box.bottom - box.top) / height,
        ],
        dtype=np.float32,
    )


def build_cache() -> None:
    frames, crops, geometry, distances = [], [], [], []
    for frame in frame_ids():
        cars = [obj for obj in load_objects(frame) if is_clear_car(obj)]
        if not cars:
            continue
        image = Image.open(image_path(frame)).convert("RGB")
        for car in cars:
            frames.append(frame)
            crops.append(crop_car(image, car.box))
            geometry.append(box_geometry(car.box, image.size))
            distances.append(car.distance_m)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE,
        frames=np.array(frames),
        crops=np.stack(crops),
        geometry=np.stack(geometry),
        distances_m=np.array(distances, dtype=np.float32),
    )


def load_cars() -> CarSet:
    if not CACHE.exists():
        build_cache()
    data = np.load(CACHE)
    return CarSet(data["frames"], data["crops"], data["geometry"], data["distances_m"])


if __name__ == "__main__":
    cars = load_cars()
    split = split_by_drive()
    for name, frames in (
        ("train", split.train),
        ("val", split.val),
        ("test", split.test),
    ):
        print(
            f"{name}: {len(frames)} frames, {len(cars.subset(frames).distances_m)} cars"
        )
