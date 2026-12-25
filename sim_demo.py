"""A short video of the camera pipeline driving in MetaDrive.

Scene 1 drives past cars and pedestrians and writes the estimated distance over each.
Scenes 2-5 let the pipeline brake on its own: a car cuts in, a person walks into the
road, the car ahead stops hard, a car stands in the lane. Scene 6 passes a car and a
person outside our lane without braking. Scene 7 repeats the cut-in next to the same
model answering 1.3 s late. Drawing lives in demo_hud.py.
"""

import math
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.component.vehicle.vehicle_type import MVehicle
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy
from PIL import Image, ImageDraw
from ultralytics import settings

import demo_hud as hud
import sim
from detectors import DETECTORS, detect_targets
from kitti import TARGET_KINDS, Box2D
from matching import choose_min_score, iou
from safety_sim import DECEL_MPS2, trigger_distance_m
from splits import split_by_drive
from train_distance import load_trained, predict_frame

settings.update({"sync": False})

VIDEO = Path("figures/demo.mp4")
FRAMES = Path("data/demo_frames")
FPS = 25
SIZE = (1920, 1080)
# The video camera is drawn taller than the screen and cut so that the horizon sits in the
# upper part of the picture instead of the middle: more road, less sky
RENDER_SIZE = (1920, 1404)
FULL_TOP = 324
HALF_TOP = 512
BACKBONE = "resnet18"

BUMPER_M = 1.45  # camera to our front bumper
SAFETY_FACTOR = 1.1
# Half our car's width plus a margin: what counts as being in our path
PATH_HALF_WIDTH_M = 1.2
# Distances are to an object's center, so its near side is this much closer
HALF_LENGTH_M = {"Car": 2.3, "Pedestrian": 0.3}
SLOW_DELAY_S = 1.3  # Depth Anything Large, median on this Mac
KIND_COLOR = {"Car": hud.CAR, "Pedestrian": hud.PEDESTRIAN}


@dataclass(frozen=True)
class Seen:
    box: Box2D
    kind: str
    distance_m: float


class Pipeline:
    def __init__(self):
        self.detector = DETECTORS["yolo11"]()
        self.model = load_trained(BACKBONE, f"sim_{BACKBONE}")
        # The detector's score thresholds are the ones chosen on KITTI validation frames
        val_frames = split_by_drive().val
        self.min_score = {
            kind: choose_min_score("yolo11", kind, val_frames) for kind in TARGET_KINDS
        }
        # The first call loads kernels and is much slower than the rest
        self.perceive(Image.new("RGB", (sim.WIDTH, sim.HEIGHT)))

    def perceive(self, image: Image.Image) -> tuple[list[Seen], float]:
        start = time.perf_counter()
        targets = [
            (d.box, d.kind)
            for d in detect_targets(self.detector, image)
            if d.score >= self.min_score[d.kind]
        ]
        distances = predict_frame(self.model, image, targets)
        seen = [Seen(box, kind, float(d)) for (box, kind), d in zip(targets, distances)]
        return seen, time.perf_counter() - start


def lateral_m(x_px: float, distance_m: float) -> float:
    return (x_px - sim.WIDTH / 2) * distance_m / sim.FOCAL_PX


def in_path(seen: Seen) -> bool:
    left = lateral_m(seen.box.left, seen.distance_m)
    right = lateral_m(seen.box.right, seen.distance_m)
    return left < PATH_HALF_WIDTH_M and right > -PATH_HALF_WIDTH_M


def brake_reach_m(speed_mps: float, delay_s: float) -> float:
    """Brake once something in our path is nearer to the camera than this.

    The stopping distance is the one from the safety simulation, with its margin.
    """
    return trigger_distance_m(speed_mps * 3.6, 2 * delay_s) * SAFETY_FACTOR + BUMPER_M


def near_side_m(seen: Seen) -> float:
    return seen.distance_m - HALF_LENGTH_M[seen.kind]


class Film:
    """Numbers the frames as they are saved."""

    def __init__(self):
        FRAMES.mkdir(parents=True, exist_ok=True)
        for old in FRAMES.glob("*.png"):
            old.unlink()
        self.count = 0

    def add(self, image: Image.Image, repeat: int = 1) -> None:
        for _ in range(repeat):
            image.save(FRAMES / f"{self.count:05d}.png", compress_level=1)
            self.count += 1

    def encode(self) -> None:
        fade_s = 0.4
        end_s = self.count / FPS
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(FPS),
                "-i",
                str(FRAMES / "%05d.png"),
                "-vf",
                f"fade=in:st=0:d={fade_s},fade=out:st={end_s - fade_s}:d={fade_s}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                str(VIDEO),
            ],
            check=True,
        )


def screen(env: MetaDriveEnv, crop_top: int, height: int) -> Image.Image:
    """What the video shows: the tall camera picture cut down to `height` rows."""
    picture = sim.camera_image(env, "display")
    return picture.crop((0, crop_top, SIZE[0], crop_top + height))


# ---------- Scene 1: driving through traffic ----------


class Driver(IDMPolicy):
    """MetaDrive's driver, but faster than the traffic around it so that it overtakes."""

    NORMAL_SPEED = 60  # km/h


def driving_scene(
    pipeline: Pipeline,
    film: Film,
    scenario: int,
    seconds: float,
    skip_s: float,
    traffic_density: float,
    caption: str,
    walkers: bool = False,
    **config,
) -> None:
    """MetaDrive's own driver steers; the pipeline only watches and measures."""
    env = sim.make_env(
        scenario,
        1,
        display_size=RENDER_SIZE,
        agent_policy=Driver,
        traffic_density=traffic_density,
        decision_repeat=2,  # 2 physics steps of 0.02 s: one env step per video frame
        **config,
    )
    view = hud.View(*RENDER_SIZE, crop_top=FULL_TOP)
    errors_m: list[float] = []
    recent_ms: list[float] = []
    try:
        env.reset(seed=scenario)
        sim.set_kitti_lens(env)
        crowd = None
        if walkers:
            # Far enough ahead that nobody appears out of thin air on screen
            crowd = sim.Walkers(
                env,
                np.random.default_rng(scenario),
                8,
                near_m=65,
                far_m=88,
                roadside=True,
            )
        for step in range(round((skip_s + seconds) * FPS)):
            _, _, terminated, truncated, _ = env.step([0, 0])
            if terminated or truncated:
                break
            if crowd:
                crowd.step()
            if step < skip_s * FPS:
                continue
            # The model sees the KITTI-sized image; the full-screen one is only for the video
            seen, elapsed_s = pipeline.perceive(sim.camera_image(env))
            truth = sim.visible_objects(env)
            recent_ms = [*recent_ms[-24:], elapsed_s * 1000]
            for s in seen:
                match = max(truth, key=lambda t: iou(t.box, s.box), default=None)
                if match and match.kind == s.kind and iou(match.box, s.box) > 0.5:
                    errors_m.append(abs(s.distance_m - match.distance_m))

            frame = screen(env, FULL_TOP, SIZE[1])
            tags = [
                hud.Tag(s.box, f"{s.distance_m:.1f} m", KIND_COLOR[s.kind])
                for s in seen
            ]
            hud.draw_tags(frame, tags, view)
            draw = ImageDraw.Draw(frame)
            hud.text(
                draw,
                (48, 1032),
                f"{env.agent.speed_km_h:.0f} km/h",
                44,
                anchor="ls",
                face=hud.BOLD,
            )
            note = f"처리 {statistics.fmean(recent_ms):.0f} ms"
            if errors_m:
                note += f"   평균 거리 오차 {statistics.fmean(errors_m):.1f} m"
            hud.text(draw, (1872, 48), note, 28, anchor="ra")
            film.add(hud.caption(frame, caption))
    finally:
        env.close()


# ---------- Scenes 2-7: braking on its own ----------

SIM_HZ = 100
STEP_S = 1 / SIM_HZ
LANE_WIDTH_M = 3.5
START_M = 10.0  # where our car starts along the lane
HALF_WIDTH_M = {"Car": 0.95, "Pedestrian": 0.3}

# Where an actor is at time t: meters ahead of our start, meters to the right of our
# lane, and its heading in radians
Pose = Callable[[float], tuple[float, float, float]]


@dataclass(frozen=True)
class Scene:
    """One situation on the straight road. `actors` says where the car and the person
    are over time; whichever is missing stays out of sight."""

    seconds: float
    speed_kmph: float
    actors: dict[str, Pose]
    captions: list[tuple[float, str]]  # (from this second on, words)

    def caption(self, t: float) -> str:
        return [words for start, words in self.captions if t >= start][-1]


def cut_in(t: float) -> tuple[float, float, float]:
    """A car in the right lane pulls into ours and stops there."""
    progress = min(max((t - 1.4) / 1.6, 0), 1)
    eased = (1 - math.cos(math.pi * progress)) / 2
    return (
        46 + 3 * eased,
        LANE_WIDTH_M * (1 - eased),
        -0.35 * math.sin(math.pi * progress),
    )


def crossing(t: float) -> tuple[float, float, float]:
    """A person waiting at the right of the road walks across at 1.5 m/s."""
    return 52, 4.5 - 1.5 * max(t - 0.5, 0), math.pi / 2


def hard_stop(t: float) -> tuple[float, float, float]:
    """The car ahead drives at our speed, then brakes as hard as we can."""
    speed, since = 50 / 3.6, max(t - 1.5, 0)
    braking_s = min(since, speed / DECEL_MPS2)
    return (
        22 + speed * (t - since) + speed * braking_s - DECEL_MPS2 * braking_s**2 / 2,
        0,
        0,
    )


def standing(t: float) -> tuple[float, float, float]:
    return 78, 0, 0


def slow_neighbor(t: float) -> tuple[float, float, float]:
    """A car in the right lane at 30 km/h, which we overtake."""
    return 20 + 30 / 3.6 * t, LANE_WIDTH_M, 0


def roadside_walker(t: float) -> tuple[float, float, float]:
    return 42 + 1.2 * t, 2.5 * LANE_WIDTH_M + 0.8, 0


CUT_IN = Scene(
    6.0,
    50,
    {"Car": cut_in},
    [
        (0, "시속 50 km로 달리는데 옆 차선 차가 끼어듭니다."),
        (2.4, "표시 구역 안에 들어오면 스스로 제동합니다."),
    ],
)
CROSSING = Scene(
    6.0,
    50,
    {"Pedestrian": crossing},
    [(0, "사람이 차도로 들어와도 같은 기준으로 멈춥니다.")],
)
HARD_STOP = Scene(
    6.0,
    50,
    {"Car": hard_stop},
    [(0, "앞차가 갑자기 멈추면 줄어드는 거리를 보고 제동합니다.")],
)
STANDING = Scene(
    6.0,
    70,
    {"Car": standing},
    [(0, "속도가 높을수록 더 멀리서 제동을 시작합니다.")],
)
PASSING = Scene(
    5.0,
    50,
    {"Car": slow_neighbor, "Pedestrian": roadside_walker},
    [(0, "내 차선 밖에 있는 차와 사람에는 제동하지 않습니다.")],
)
LATE_CAPTIONS = [
    (0, f"같은 모델인데 인식 결과만 {SLOW_DELAY_S}초 늦게 받으면,"),
    (2.6, "제동하지 못하고 충돌합니다."),
]


@dataclass(frozen=True)
class Moment:
    """One simulation step of one run, enough to draw it again later."""

    t: float
    ego_m: float
    speed_mps: float
    seen: list[Seen]  # what the pipeline last reported, possibly long ago
    reach_m: float
    braking: bool
    outcome: str | None  # "정지" or "충돌" once it is over


@dataclass
class Run:
    scene: Scene
    moments: list[Moment] = field(default_factory=list)
    delays_s: list[float] = field(default_factory=list)
    summary: str = "제동 없이 통과"


class Stage:
    """A straight empty road where we move our car and the others by hand.

    MetaDrive only draws what the camera sees. Speeds and positions follow the same
    constant-deceleration braking as the safety simulation.
    """

    def __init__(self):
        self.env: MetaDriveEnv = sim.make_env(
            0,
            1,
            display_size=RENDER_SIZE,
            map="SSSSSS",
            traffic_density=0.0,
            random_spawn_lane_index=False,
        )
        self.env.reset(seed=0)
        sim.set_kitti_lens(self.env)
        self.lane = self.env.agent.lane
        # Spawn them on the road, then keep whichever is not in the scene behind us
        spawn = self.lane.position(START_M + 40, LANE_WIDTH_M)
        car = self.env.engine.spawn_object(
            MVehicle, vehicle_config={}, position=spawn, heading=0
        )
        # Let both cars settle on their wheels and remember that height: a car we move
        # by hand does not fall, and one hanging above the road looks farther away
        for _ in range(50):
            self.env.step([0, 0])
        self.rest_m = {"Car": car.origin.getZ(), "ego": self.env.agent.origin.getZ()}
        car.set_static(True)
        walker = self.env.engine.spawn_object(
            Pedestrian, position=spawn, heading_theta=0
        )
        self.actors = {"Car": car, "Pedestrian": walker}

    def place(self, scene: Scene, t: float, ego_m: float) -> None:
        heading = self.lane.heading_theta_at(0)
        self.env.agent.set_position(
            self.lane.position(START_M + ego_m, 0), self.rest_m["ego"]
        )
        self.env.agent.set_heading_theta(heading)
        for kind, actor in self.actors.items():
            if kind not in scene.actors:
                actor.set_position(self.lane.position(START_M + ego_m - 60, 0))
                continue
            ahead, right, turn = scene.actors[kind](t)
            actor.set_position(
                self.lane.position(START_M + ahead, right), self.rest_m.get(kind)
            )
            actor.set_heading_theta(heading + turn)
            if kind == "Pedestrian":
                # Only to make the legs move; we set the position ourselves
                direction = [math.cos(heading + turn), math.sin(heading + turn)]
                actor.set_velocity(direction, 1.2)
                self.env.engine.taskMgr.step()

    def simulate(self, pipeline: Pipeline, scene: Scene, extra_delay_s: float) -> Run:
        run = Run(scene)
        ego_m, speed_mps = 0.0, scene.speed_kmph / 3.6
        braking, outcome = False, None
        shown: list[Seen] = []
        pending: list[Seen] | None = None
        delay_s = ready_at_s = 0.0
        for step in range(round(scene.seconds * SIM_HZ)):
            t = step * STEP_S
            self.place(scene, t, ego_m)
            # A result only becomes usable once its delay has passed
            if pending is not None and t >= ready_at_s:
                shown, pending = pending, None
                reach_m = brake_reach_m(speed_mps, delay_s)
                if any(in_path(s) and near_side_m(s) <= reach_m for s in shown):
                    braking = True
            if pending is None:
                pending, elapsed_s = pipeline.perceive(sim.camera_image(self.env))
                delay_s = elapsed_s + extra_delay_s
                ready_at_s = t + delay_s
                run.delays_s.append(delay_s)
            run.moments.append(
                Moment(
                    t,
                    ego_m,
                    speed_mps,
                    shown,
                    brake_reach_m(speed_mps, delay_s),
                    braking,
                    outcome,
                )
            )
            if outcome is not None:
                continue
            if braking:
                speed_mps = max(0.0, speed_mps - DECEL_MPS2 * STEP_S)
            ego_m += speed_mps * STEP_S
            gaps_m = []
            for kind, pose in scene.actors.items():
                ahead, right, _ = pose(t)
                if abs(right) < 0.95 + HALF_WIDTH_M[kind]:
                    gaps_m.append(
                        ahead
                        - ego_m
                        - sim.CAMERA_FORWARD_M
                        - BUMPER_M
                        - HALF_LENGTH_M[kind]
                    )
            if any(-3 < gap <= 0 for gap in gaps_m):
                run.summary = f"{speed_mps * 3.6:.0f} km/h로 충돌"
                outcome, speed_mps = "충돌", 0.0
            elif braking and speed_mps == 0:
                outcome = "정지"
                ahead_m = [gap for gap in gaps_m if gap > 0]
                run.summary = (
                    f"{min(ahead_m):.1f} m 앞에서 정지"
                    if ahead_m
                    else "정지 (앞이 비었음)"
                )
        return run

    def frame(self, run: Run, k: int, delay_label: str, half: bool) -> Image.Image:
        """Draw step k of a run. `half` keeps a band of it, for two runs on screen."""
        now = run.moments[k]
        self.place(run.scene, now.t, now.ego_m)
        crop_top, height = (HALF_TOP, SIZE[1] // 2) if half else (FULL_TOP, SIZE[1])
        frame = screen(self.env, crop_top, height)
        view = hud.View(*RENDER_SIZE, crop_top=crop_top)
        frame = hud.draw_brake_zone(
            frame,
            view,
            now.reach_m,
            PATH_HALF_WIDTH_M,
            hud.DANGER if now.braking else hud.WHITE,
        )
        tags = [
            hud.Tag(
                s.box,
                f"{s.distance_m:.1f} m",
                hud.DANGER if in_path(s) else KIND_COLOR[s.kind],
            )
            for s in now.seen
        ]
        hud.draw_tags(frame, tags, view)
        draw = ImageDraw.Draw(frame)
        # In the split view the subtitle sits at the very bottom, so keep clear of it
        left, right, y = (48, SIZE[0] - 48, 64) if half else (48, SIZE[0] - 48, 1032)
        speed = f"{now.speed_mps * 3.6:.0f} km/h"
        hud.text(draw, (left, y), speed, 44, anchor="ls", face=hud.BOLD)
        status = now.outcome or ("제동" if now.braking else "")
        color = hud.STOPPED if now.outcome == "정지" else hud.DANGER
        hud.text(draw, (left + 252, y), status, 44, color, "ls", hud.BOLD)
        hud.text(draw, (right, y), delay_label, 28, anchor="rs")
        return frame

    def close(self) -> None:
        self.env.close()


def delay_label(run: Run) -> str:
    return f"인식 지연 {statistics.median(run.delays_s) * 1000:.0f} ms"


def braking_scenes(pipeline: Pipeline, film: Film) -> None:
    stage = Stage()
    stride = SIM_HZ // FPS
    try:
        scenes = {
            "cut-in": CUT_IN,
            "crossing": CROSSING,
            "hard stop": HARD_STOP,
            "standing car": STANDING,
            "passing": PASSING,
        }
        runs = {
            name: stage.simulate(pipeline, scene, 0.0) for name, scene in scenes.items()
        }
        runs["late cut-in"] = late = stage.simulate(pipeline, CUT_IN, SLOW_DELAY_S)
        for name, scene in scenes.items():
            run = runs[name]
            for k in range(0, len(run.moments), stride):
                frame = stage.frame(run, k, delay_label(run), half=False)
                film.add(hud.caption(frame, scene.caption(run.moments[k].t)))

        fast = runs["cut-in"]
        late_label = f"인식 지연 {SLOW_DELAY_S}초 (같은 모델)"
        for k in range(0, len(fast.moments), stride):
            both = Image.new("RGB", SIZE)
            both.paste(stage.frame(fast, k, delay_label(fast), half=True), (0, 0))
            both.paste(stage.frame(late, k, late_label, half=True), (0, SIZE[1] // 2))
            ImageDraw.Draw(both).line(
                [0, SIZE[1] // 2, SIZE[0], SIZE[1] // 2], fill=(0, 0, 0), width=4
            )
            t = fast.moments[k].t
            words = [words for start, words in LATE_CAPTIONS if t >= start][-1]
            both = hud.caption(both, words)
            film.add(both)
        film.add(both, repeat=FPS)
        for name, run in runs.items():
            print(f"{name}: {run.summary}, {delay_label(run)}")
    finally:
        stage.close()


def main() -> None:
    film = Film()
    pipeline = Pipeline()
    driving_scene(
        pipeline,
        film,
        181,
        seconds=7,
        skip_s=6,
        traffic_density=0.12,
        caption="카메라 한 대로 앞의 차와 사람을 찾고, 각각의 거리를 잽니다.",
        walkers=True,
        map="SSSSSS",
    )
    braking_scenes(pipeline, film)
    film.encode()
    print(f"saved {VIDEO} ({film.count / FPS:.1f} s)")


if __name__ == "__main__":
    main()
