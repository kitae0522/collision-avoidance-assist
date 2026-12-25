"""Cars and pedestrians seen by the KITTI-like camera in MetaDrive, labeled with their
true distance."""

import argparse
from pathlib import Path

import numpy as np
from metadrive.policy.idm_policy import IDMPolicy

import sim
from object_dataset import ObjectSet, box_geometry, crop_object
from splits import Split

CACHE = Path("data/cache/sim_objects.npz")
GROUPS = Path("data/cache/sim_groups")
# Scenarios are whole drives on their own random map, so splitting by scenario keeps
# near-identical frames of one drive out of more than one part
TRAIN_SCENARIOS = range(160)
VAL_SCENARIOS = range(160, 180)
TEST_SCENARIOS = range(180, 220)
# MetaDrive's traffic has no pedestrians, so some scenarios are driven a second time with
# pedestrians placed ahead of the car
WALKER_FIRSTS = [0, 10, 20, 30, 40, 50, 160, 180, 190]
SCENARIOS_PER_ENV = 10
STEPS_PER_SCENARIO = 300
CAPTURE_EVERY = 5


def frame_id(scenario: int, step: int, walkers: bool) -> str:
    return f"{'p' if walkers else 's'}{scenario:04d}_{step:04d}"


def scenario_of(frame: str) -> int:
    return int(frame[1:5])


def capture_scenarios(
    first: int, rng: np.random.Generator, walkers: bool
) -> list[tuple]:
    rows = []
    # MetaDrive fixes traffic density per environment, so vary it per group of scenarios
    env = sim.make_env(
        first,
        SCENARIOS_PER_ENV,
        agent_policy=IDMPolicy,
        traffic_density=float(
            rng.uniform(0.05, 0.2) if walkers else rng.uniform(0.1, 0.4)
        ),
        random_lane_width=True,
        random_lane_num=True,
    )
    try:
        for scenario in range(first, first + SCENARIOS_PER_ENV):
            env.reset(seed=scenario)
            sim.set_kitti_lens(env)
            crowd = sim.Walkers(env, rng) if walkers else None
            for step in range(STEPS_PER_SCENARIO):
                _, _, terminated, truncated, _ = env.step([0, 0])
                if terminated or truncated:
                    break
                if crowd:
                    crowd.step()
                if step % CAPTURE_EVERY:
                    continue
                objects = sim.visible_objects(env)
                if not objects:
                    continue
                image = sim.camera_image(env)
                for obj in objects:
                    rows.append(
                        (
                            frame_id(scenario, step, walkers),
                            obj.kind,
                            crop_object(image, obj.box),
                            box_geometry(obj.box, image.size, obj.kind),
                            obj.distance_m,
                        )
                    )
            if crowd:
                crowd.clear()
    finally:
        env.close()
    return rows


def group_path(first: int, walkers: bool) -> Path:
    return GROUPS / f"{'walkers' if walkers else 'scenarios'}_{first:04d}.npz"


def all_groups() -> list[tuple[int, bool]]:
    plain = [
        (first, False) for first in range(0, TEST_SCENARIOS.stop, SCENARIOS_PER_ENV)
    ]
    return plain + [(first, True) for first in WALKER_FIRSTS]


def build_cache(shard: int, shards: int) -> None:
    """Capture each group of scenarios into its own file, skipping groups already
    captured, so an interrupted run picks up where it stopped. Several processes can
    each take one shard of the groups."""
    GROUPS.mkdir(parents=True, exist_ok=True)
    for first, walkers in all_groups()[shard::shards]:
        if group_path(first, walkers).exists():
            continue
        # Seed per group so a resumed run draws the same traffic
        rng = np.random.default_rng(first + 1000 * walkers)
        frames, kinds, crops, geometry, distances = zip(
            *capture_scenarios(first, rng, walkers)
        )
        np.savez(
            group_path(first, walkers),
            frames=np.array(frames),
            kinds=np.array(kinds),
            crops=np.stack(crops),
            geometry=np.stack(geometry),
            distances_m=np.array(distances, dtype=np.float32),
        )
        print(
            f"{group_path(first, walkers).stem}: {len(frames)} objects, "
            f"{kinds.count('Pedestrian')} pedestrians",
            flush=True,
        )


def merge_groups() -> None:
    groups = []
    for first, walkers in all_groups():
        group = dict(np.load(group_path(first, walkers)))
        # Groups captured before pedestrians were added hold only cars
        group.setdefault("kinds", np.array(["Car"] * len(group["frames"])))
        groups.append(group)
    np.savez(CACHE, **{k: np.concatenate([g[k] for g in groups]) for k in groups[0]})


def load_sim_object_set() -> ObjectSet:
    data = np.load(CACHE)
    return ObjectSet(
        data["frames"],
        data["kinds"],
        data["crops"],
        data["geometry"],
        data["distances_m"],
    )


def split_by_scenario(objects: ObjectSet) -> Split:
    def frames_in(scenarios: range) -> set[str]:
        return {f for f in objects.frames if scenario_of(f) in scenarios}

    return Split(
        frames_in(TRAIN_SCENARIOS), frames_in(VAL_SCENARIOS), frames_in(TEST_SCENARIOS)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N")
    )
    args = parser.parse_args()
    if args.rebuild:
        build_cache(*args.shard)
        if args.shard[1] > 1:
            raise SystemExit
        merge_groups()
    objects = load_sim_object_set()
    split = split_by_scenario(objects)
    for name in ("train", "val", "test"):
        part = objects.in_frames(getattr(split, name))
        print(
            f"{name}: {len(getattr(split, name))} frames, "
            f"{(part.kinds == 'Car').sum()} cars, "
            f"{(part.kinds == 'Pedestrian').sum()} pedestrians, "
            f"distance median {np.median(part.distances_m):.1f} m"
        )
