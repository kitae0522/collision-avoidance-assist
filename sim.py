"""MetaDrive driving with a camera set up like the KITTI one, and labels for what it sees."""

import math
from dataclasses import dataclass

import numpy as np
from metadrive.component.sensors.depth_camera import DepthCamera
from metadrive.component.sensors.instance_camera import InstanceCamera
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.component.vehicle.base_vehicle import BaseVehicle
from metadrive.envs.metadrive_env import MetaDriveEnv
from PIL import Image

from kitti import Box2D

# KITTI left color camera: 1242x375 image, 721.5 px focal length, 1.65 m above the road
WIDTH, HEIGHT, FOCAL_PX = 1242, 375, 721.5
CAMERA_FORWARD_M, CAMERA_HEIGHT_M = 0.8, 1.65
MAX_DISTANCE_M = 80
MIN_BOX_HEIGHT_PX = 12
# Like KITTI's filter: keep a car only if little of it is outside the image or behind
# something closer
MAX_TRUNCATED_SHARE = 0.3
MAX_OCCLUDED_SHARE = 0.3


# A walking pedestrian's arms and legs reach past the body MetaDrive declares for it
PEDESTRIAN_REACH_M = 1.2
PEDESTRIAN_HEIGHT_M = 1.85


@dataclass(frozen=True)
class SimObject:
    box: Box2D
    distance_m: float
    kind: str  # "Car" or "Pedestrian", as in KITTI


def make_env(
    start_seed: int,
    num_scenarios: int,
    display_size: tuple[int, int] | None = None,
    **config,
) -> MetaDriveEnv:
    """`display_size` adds a larger "display" camera with the same view, for video only."""
    sensors = {
        "rgb": (RGBCamera, WIDTH, HEIGHT),
        "instance": (InstanceCamera, WIDTH, HEIGHT),
        "depth": (DepthCamera, WIDTH, HEIGHT),
    }
    if display_size:
        sensors["display"] = (RGBCamera, *display_size)
    env = MetaDriveEnv(
        dict(
            use_render=False,
            image_observation=True,
            norm_pixel=False,
            sensors=sensors,
            vehicle_config={"image_source": "rgb"},
            interface_panel=[],
            start_seed=start_seed,
            num_scenarios=num_scenarios,
            log_level=50,
            **config,
        )
    )
    return env


def set_kitti_lens(env: MetaDriveEnv) -> None:
    for name in ("rgb", "instance", "depth", "display"):
        if name not in env.config["sensors"]:
            continue
        # A larger image keeps the same view across; a taller one sees more above and below
        _, width, height = env.config["sensors"][name]
        focal_px = FOCAL_PX * width / WIDTH
        env.engine.get_sensor(name).get_lens().setFov(
            math.degrees(2 * math.atan(width / 2 / focal_px)),
            math.degrees(2 * math.atan(height / 2 / focal_px)),
        )


def render(env: MetaDriveEnv, name: str, to_float: bool = False) -> np.ndarray:
    # The vehicle's origin sits above the road (z = 0), so mount the camera relative to it
    origin_height_m = env.agent.origin.getZ()
    return env.engine.get_sensor(name).perceive(
        to_float=to_float,
        new_parent_node=env.agent.origin,
        position=(0, CAMERA_FORWARD_M, CAMERA_HEIGHT_M - origin_height_m),
        hpr=(0, 0, 0),
    )


def camera_image(env: MetaDriveEnv, name: str = "rgb") -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(render(env, name)[..., ::-1]))


def depth_m(env: MetaDriveEnv) -> np.ndarray:
    """Distance along the camera axis for every pixel, terrain included."""
    lens = env.engine.get_sensor("depth").get_lens()
    near, far = lens.getNear(), lens.getFar()
    d = render(env, "depth", to_float=True)[..., 0].astype(np.float64)
    return 2 * near * far / ((far + near) - (2 * d - 1) * (far - near))


class CameraFrame:
    """Where things are relative to the camera: forward, right, up in meters."""

    def __init__(self, env: MetaDriveEnv):
        ego = env.agent
        self.forward = np.array(ego.heading)
        self.right = np.array([self.forward[1], -self.forward[0]])
        self.origin = np.array(ego.position) + self.forward * CAMERA_FORWARD_M

    def forward_m(self, point: np.ndarray) -> float:
        return float((point - self.origin) @ self.forward)

    def project(self, point: np.ndarray, height_m: float) -> tuple[float, float]:
        d = point - self.origin
        forward, right = d @ self.forward, d @ self.right
        u = WIDTH / 2 + FOCAL_PX * right / forward
        v = HEIGHT / 2 - FOCAL_PX * (height_m - CAMERA_HEIGHT_M) / forward
        return u, v


@dataclass(frozen=True)
class Body:
    """The space an object takes up on the ground, for projecting it into the image."""

    kind: str
    center: np.ndarray
    heading_rad: float
    length_m: float
    width_m: float
    height_m: float


def body_of(obj) -> Body | None:
    if isinstance(obj, BaseVehicle):
        return Body(
            "Car",
            np.array(obj.position),
            obj.heading_theta,
            obj.LENGTH,
            obj.WIDTH,
            obj.HEIGHT,
        )
    if isinstance(obj, Pedestrian):
        return Body(
            "Pedestrian",
            np.array(obj.position),
            0.0,
            PEDESTRIAN_REACH_M,
            PEDESTRIAN_REACH_M,
            PEDESTRIAN_HEIGHT_M,
        )
    return None


def full_box(body: Body, camera: CameraFrame) -> Box2D | None:
    """The 2D box the whole object would cover if nothing hid any part of it."""
    heading = np.array([math.cos(body.heading_rad), math.sin(body.heading_rad)])
    side = np.array([-heading[1], heading[0]])
    points = []
    for along in (-1, 1):
        for across in (-1, 1):
            corner = (
                body.center
                + heading * along * body.length_m / 2
                + side * across * body.width_m / 2
            )
            if camera.forward_m(corner) < 0.5:
                return None
            points += [camera.project(corner, 0), camera.project(corner, body.height_m)]
    us, vs = zip(*points)
    return Box2D(min(us), min(vs), max(us), max(vs))


def visible_objects(env: MetaDriveEnv) -> list[SimObject]:
    """Cars and pedestrians in view, neither cut off by the image edge nor mostly hidden."""
    camera = CameraFrame(env)
    instance = render(env, "instance")[..., :3].astype(np.int16)
    depth = depth_m(env)
    found = []
    for obj in env.engine.get_objects().values():
        body = None if obj is env.agent else body_of(obj)
        if body is None:
            continue
        distance = camera.forward_m(body.center)
        if not 2 < distance < MAX_DISTANCE_M:
            continue
        whole = full_box(body, camera)
        if whole is None:
            continue
        left, top = max(0, int(whole.left)), max(0, int(whole.top))
        right, bottom = (
            min(WIDTH, int(whole.right) + 1),
            min(HEIGHT, int(whole.bottom) + 1),
        )
        if right <= left or bottom <= top:
            continue
        in_image = (right - left) * (bottom - top)
        whole_area = (whole.right - whole.left) * (whole.bottom - whole.top)
        if 1 - in_image / whole_area > MAX_TRUNCATED_SHARE:
            continue
        # The instance camera draws each object in its own color, BGR order
        color = np.round(np.array(env.engine.id_c[obj.id])[:3] * 255)[::-1]
        # Only look where the object can be, so a similar color elsewhere is not mistaken for it
        own = np.all(np.abs(instance[top:bottom, left:right] - color) <= 1, axis=-1)
        ys, xs = np.nonzero(own)
        if len(ys) < 20 or ys.max() + 1 - ys.min() < MIN_BOX_HEIGHT_PX:
            continue
        box = Box2D(
            float(left + xs.min()),
            float(top + ys.min()),
            float(left + xs.max() + 1),
            float(top + ys.max() + 1),
        )
        # Depth covers other objects and terrain alike: anything nearer than the object's
        # near side hides it. A pedestrian fills little of its box, so look inside the
        # visible box rather than the whole one.
        if body.kind == "Car":
            region = depth[top:bottom, left:right]
        else:
            region = depth[
                int(box.top) : int(box.bottom), int(box.left) : int(box.right)
            ]
        if (region < distance - body.length_m / 2 - 1).mean() > MAX_OCCLUDED_SHARE:
            continue
        found.append(SimObject(box, distance, body.kind))
    return found


class Walkers:
    """Keeps a few pedestrians ahead of our car, standing or walking in random directions."""

    def __init__(
        self,
        env: MetaDriveEnv,
        rng: np.random.Generator,
        count: int = 6,
        near_m: float = 18,
        far_m: float = 80,
        roadside: bool = False,
    ):
        """`roadside` keeps everyone beside the rightmost lane, walking along the road."""
        self.env, self.rng, self.count = env, rng, count
        self.near_m, self.far_m, self.roadside = near_m, far_m, roadside
        self.walking: dict[Pedestrian, tuple[np.ndarray, float]] = {}

    def step(self) -> None:
        camera = CameraFrame(self.env)
        for walker in list(self.walking):
            offset = np.array(walker.position) - camera.origin
            forward, right = offset @ camera.forward, offset @ camera.right
            # Take away the ones we passed and the ones we are about to run into
            if forward < 3 or forward > 90 or (forward < 9 and abs(right) < 2.5):
                self.env.engine.clear_objects([walker.id])
                del self.walking[walker]
        while len(self.walking) < self.count:
            forward = self.rng.uniform(self.near_m, self.far_m)
            if self.roadside:
                lane = self.env.agent.navigation.current_ref_lanes[-1]
                along, _ = lane.local_coordinates(self.env.agent.position)
                beside = lane.width / 2 + self.rng.uniform(0.6, 1.6)
                position = lane.position(along + forward, beside)
                angle = lane.heading_theta_at(along + forward)
                angle += math.pi * (self.rng.random() < 0.5)
            else:
                right = self.rng.uniform(-9, 9)
                position = (
                    camera.origin + camera.forward * forward + camera.right * right
                )
                angle = self.rng.uniform(0, 2 * math.pi)
            direction = np.array([math.cos(angle), math.sin(angle)])
            speed = 0.0 if self.rng.random() < 0.3 else 1.2
            walker = self.env.engine.spawn_object(
                Pedestrian, position=position, heading_theta=angle
            )
            self.walking[walker] = (direction, speed)
        for walker, (direction, speed) in self.walking.items():
            walker.set_velocity(direction, speed)

    def clear(self) -> None:
        """MetaDrive refuses to start the next scenario while these are still around."""
        self.env.engine.clear_objects([walker.id for walker in self.walking])
        self.walking = {}
