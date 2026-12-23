from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from kitti import Box2D, frame_ids, image_path, is_target, load_objects
from splits import split_by_drive

CROP_SIZE = 96
CACHE = Path("data/cache/objects.npz")


@dataclass(frozen=True)
class ObjectSet:
    frames: np.ndarray
    kinds: np.ndarray
    crops: np.ndarray
    geometry: np.ndarray
    distances_m: np.ndarray

    def subset(self, mask: np.ndarray) -> "ObjectSet":
        return ObjectSet(
            self.frames[mask],
            self.kinds[mask],
            self.crops[mask],
            self.geometry[mask],
            self.distances_m[mask],
        )

    def in_frames(self, frame_ids: set[str]) -> "ObjectSet":
        return self.subset(np.isin(self.frames, sorted(frame_ids)))

    def of_kind(self, kind: str) -> "ObjectSet":
        return self.subset(self.kinds == kind)


def crop_object(image: Image.Image, box: Box2D) -> np.ndarray:
    crop = image.crop((box.left, box.top, box.right, box.bottom))
    return np.asarray(crop.resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR))


def box_geometry(box: Box2D, image_size: tuple[int, int], kind: str) -> np.ndarray:
    """Box position and size as fractions of the image, plus 1 for a pedestrian."""
    width, height = image_size
    return np.array(
        [
            box.left / width,
            box.top / height,
            box.right / width,
            box.bottom / height,
            (box.right - box.left) / width,
            (box.bottom - box.top) / height,
            kind == "Pedestrian",
        ],
        dtype=np.float32,
    )


def build_cache() -> None:
    frames, kinds, crops, geometry, distances = [], [], [], [], []
    for frame in frame_ids():
        targets = [obj for obj in load_objects(frame) if is_target(obj)]
        if not targets:
            continue
        image = Image.open(image_path(frame)).convert("RGB")
        for obj in targets:
            frames.append(frame)
            kinds.append(obj.kind)
            crops.append(crop_object(image, obj.box))
            geometry.append(box_geometry(obj.box, image.size, obj.kind))
            distances.append(obj.distance_m)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE,
        frames=np.array(frames),
        kinds=np.array(kinds),
        crops=np.stack(crops),
        geometry=np.stack(geometry),
        distances_m=np.array(distances, dtype=np.float32),
    )


def load_object_set() -> ObjectSet:
    if not CACHE.exists():
        build_cache()
    data = np.load(CACHE)
    return ObjectSet(
        data["frames"],
        data["kinds"],
        data["crops"],
        data["geometry"],
        data["distances_m"],
    )


if __name__ == "__main__":
    objects = load_object_set()
    split = split_by_drive()
    for name in ("train", "val", "test"):
        part = objects.in_frames(getattr(split, name))
        counts = ", ".join(
            f"{len(part.of_kind(k).distances_m)} {k}" for k in np.unique(part.kinds)
        )
        print(f"{name}: {counts}")
