from dataclasses import dataclass
from pathlib import Path

KITTI_ROOT = Path("data/kitti/training")
TARGET_KINDS = ("Car", "Pedestrian")


@dataclass(frozen=True)
class Box2D:
    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True)
class KittiObject:
    kind: str
    truncated: float
    occluded: int
    box: Box2D
    length_m: float
    distance_m: float


def load_objects(frame_id: str) -> list[KittiObject]:
    objects = []
    for line in (KITTI_ROOT / "label_2" / f"{frame_id}.txt").read_text().splitlines():
        f = line.split()
        objects.append(
            KittiObject(
                kind=f[0],
                truncated=float(f[1]),
                occluded=int(f[2]),
                box=Box2D(*map(float, f[4:8])),
                length_m=float(f[10]),
                distance_m=float(f[13]),
            )
        )
    return objects


def is_target(obj: KittiObject) -> bool:
    """A car or pedestrian that is mostly inside the image and mostly visible."""
    return obj.kind in TARGET_KINDS and obj.truncated < 0.3 and obj.occluded <= 1


def image_path(frame_id: str) -> Path:
    return KITTI_ROOT / "image_2" / f"{frame_id}.png"


def frame_ids() -> list[str]:
    return sorted(p.stem for p in (KITTI_ROOT / "label_2").glob("*.txt"))
