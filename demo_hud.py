"""Drawing for the demo video: boxes with distances, the brake zone, a few numbers.

Nothing here decides anything. It only draws what sim_demo.py computed.
"""

from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

import sim
from kitti import Box2D

FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
BOLD, MEDIUM = 6, 2  # face indexes inside the font file

WHITE = (255, 255, 255)
CAR = (90, 210, 255)
PEDESTRIAN = (255, 176, 64)
DANGER = (255, 70, 70)
STOPPED = (80, 220, 130)

Color = tuple[int, int, int]
LABEL_SIZE = 28


def font(size: int, face: int = MEDIUM) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size, index=face)


@dataclass(frozen=True)
class View:
    """How the model's 1242x375 image sits inside a larger picture drawn for the video.

    The video camera has the same position and width of view but sees more sky and
    road, so a pixel of the model's image lands at a scaled and shifted place.
    """

    width: int
    height: int  # as rendered, before cutting rows off
    crop_top: int = 0  # rows cut off the top after rendering

    @property
    def scale(self) -> float:
        return self.width / sim.WIDTH

    def point(self, u: float, v: float) -> tuple[float, float]:
        shift = (self.height - sim.HEIGHT * self.scale) / 2 - self.crop_top
        return u * self.scale, v * self.scale + shift


@dataclass(frozen=True)
class Tag:
    box: Box2D
    label: str
    color: Color


def text(
    draw: ImageDraw.ImageDraw,
    at: tuple[float, float],
    words: str,
    size: int,
    color: Color = WHITE,
    anchor: str = "la",
    face: int = MEDIUM,
) -> None:
    draw.text(
        at,
        words,
        fill=color,
        font=font(size, face),
        anchor=anchor,
        stroke_width=max(2, size // 12),
        stroke_fill=(0, 0, 0),
    )


def draw_tags(image: Image.Image, tags: list[Tag], view: View) -> None:
    """Box every object. Label the nearest first and skip a label that would cover another."""
    draw = ImageDraw.Draw(image)
    labels: list[tuple[float, float, float, float]] = []
    for tag in sorted(tags, key=lambda t: t.box.bottom, reverse=True):
        left, top = view.point(tag.box.left, tag.box.top)
        right, bottom = view.point(tag.box.right, tag.box.bottom)
        draw.rectangle([left, top, right, bottom], outline=tag.color, width=3)
        at = ((left + right) / 2, top - 6)
        area = draw.textbbox(at, tag.label, font=font(LABEL_SIZE, BOLD), anchor="mb")
        if any(
            area[0] < b[2] and area[2] > b[0] and area[1] < b[3] and area[3] > b[1]
            for b in labels
        ):
            continue
        labels.append(area)
        text(draw, at, tag.label, LABEL_SIZE, tag.color, "mb", BOLD)


def draw_brake_zone(
    image: Image.Image, view: View, reach_m: float, half_width_m: float, color: Color
) -> Image.Image:
    """Outline the stretch of road where a car or person makes the pipeline brake."""

    def ground(forward_m: float, right_m: float) -> tuple[float, float]:
        u = sim.WIDTH / 2 + sim.FOCAL_PX * right_m / forward_m
        v = sim.HEIGHT / 2 + sim.FOCAL_PX * sim.CAMERA_HEIGHT_M / forward_m
        return view.point(u, v)

    near_m = 3.0
    reach_m = max(reach_m, near_m + 0.5)
    corners = [
        ground(near_m, -half_width_m),
        ground(reach_m, -half_width_m),
        ground(reach_m, half_width_m),
        ground(near_m, half_width_m),
    ]
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.polygon(corners, fill=(*color, 40))
    draw.line([corners[0], corners[1]], fill=(*color, 200), width=3)
    draw.line([corners[3], corners[2]], fill=(*color, 200), width=3)
    draw.line([corners[1], corners[2]], fill=(*color, 230), width=4)
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")


def caption(image: Image.Image, words: str) -> Image.Image:
    """A subtitle on a dark band at the bottom center."""
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    at = (image.width / 2, image.height - 58)
    left, top, right, bottom = draw.textbbox(at, words, font=font(40), anchor="mm")
    draw.rounded_rectangle(
        [left - 24, top - 14, right + 24, bottom + 14], radius=10, fill=(0, 0, 0, 170)
    )
    draw.text(at, words, fill=(255, 255, 255, 255), font=font(40), anchor="mm")
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")
