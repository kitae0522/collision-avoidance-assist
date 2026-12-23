import random
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from kitti import frame_ids, is_target, load_objects

MAPPING = Path("data/kitti/devkit/mapping")
SEED = 0
TEST_FRACTION = 0.15
VAL_FRACTION = 0.1


@dataclass(frozen=True)
class Split:
    train: set[str]
    val: set[str]
    test: set[str]


@cache
def frame_drives() -> dict[str, str]:
    drives = [
        line.split()[1]
        for line in (MAPPING / "train_mapping.txt").read_text().splitlines()
    ]
    order = [
        int(i) for i in (MAPPING / "train_rand.txt").read_text().strip().split(",")
    ]
    return {f"{frame:06d}": drives[index - 1] for frame, index in enumerate(order)}


def clear_count(frame: str, kind: str) -> int:
    return sum(is_target(o) and o.kind == kind for o in load_objects(frame))


def assign_drives(
    by_drive: dict[str, list[str]], weight, already: dict[str, int]
) -> dict[str, str]:
    """Shuffle drives and fill test, then val, then train until each holds its share
    of the total weight (frames or pedestrians), counting what `already` holds."""
    drives = sorted(by_drive)
    random.Random(SEED).shuffle(drives)
    total = sum(already.values()) + sum(weight(f) for d in drives for f in by_drive[d])
    held = dict(already)
    assigned = {}
    for drive in drives:
        if held["test"] < TEST_FRACTION * total:
            name = "test"
        elif held["val"] < VAL_FRACTION * total:
            name = "val"
        else:
            name = "train"
        assigned[drive] = name
        held[name] += sum(weight(f) for f in by_drive[drive])
    return assigned


@cache
def split_by_drive() -> Split:
    """Split frames so that no drive appears in two parts.

    Drives with cars are assigned first, balanced by frame count. Drives with only
    pedestrians are assigned next, balanced so each part gets its share of pedestrians.
    """
    drives = frame_drives()
    by_drive: dict[str, list[str]] = {}
    for frame in frame_ids():
        if clear_count(frame, "Car") or clear_count(frame, "Pedestrian"):
            by_drive.setdefault(drives[frame], []).append(frame)

    car_drives = {
        d: [f for f in frames if clear_count(f, "Car")]
        for d, frames in by_drive.items()
        if any(clear_count(f, "Car") for f in frames)
    }
    part_of = assign_drives(car_drives, lambda f: 1, {"test": 0, "val": 0, "train": 0})

    pedestrians_held = {"test": 0, "val": 0, "train": 0}
    for drive, part in part_of.items():
        pedestrians_held[part] += sum(
            clear_count(f, "Pedestrian") for f in by_drive[drive]
        )
    pedestrian_drives = {d: f for d, f in by_drive.items() if d not in part_of}
    part_of |= assign_drives(
        pedestrian_drives, lambda f: clear_count(f, "Pedestrian"), pedestrians_held
    )

    parts = {"test": set(), "val": set(), "train": set()}
    for drive, frames in by_drive.items():
        parts[part_of[drive]].update(frames)
    return Split(**parts)


if __name__ == "__main__":
    split = split_by_drive()
    drives = frame_drives()
    for name in ("train", "val", "test"):
        frames = getattr(split, name)
        print(
            f"{name}: {len(frames)} frames from {len({drives[f] for f in frames})} drives, "
            f"{sum(clear_count(f, 'Car') for f in frames)} cars, "
            f"{sum(clear_count(f, 'Pedestrian') for f in frames)} pedestrians"
        )
