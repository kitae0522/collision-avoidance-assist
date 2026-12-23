import random
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from kitti import frame_ids, is_clear_car, load_objects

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


@cache
def frames_with_cars() -> tuple[str, ...]:
    return tuple(f for f in frame_ids() if any(map(is_clear_car, load_objects(f))))


@cache
def split_by_drive() -> Split:
    frames = frames_with_cars()
    by_drive: dict[str, list[str]] = {}
    for frame in frames:
        by_drive.setdefault(frame_drives()[frame], []).append(frame)
    drives = sorted(by_drive)
    random.Random(SEED).shuffle(drives)

    test, val, train = set(), set(), set()
    for drive in drives:
        if len(test) < TEST_FRACTION * len(frames):
            test.update(by_drive[drive])
        elif len(val) < VAL_FRACTION * len(frames):
            val.update(by_drive[drive])
        else:
            train.update(by_drive[drive])
    return Split(train, val, test)


if __name__ == "__main__":
    split = split_by_drive()
    drives = frame_drives()
    for name in ("train", "val", "test"):
        frames = getattr(split, name)
        print(
            f"{name}: {len(frames)} frames from {len({drives[f] for f in frames})} drives"
        )
