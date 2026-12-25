import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from distance_model import DistanceNet
from kitti import TARGET_KINDS, Box2D, image_path, is_target, load_objects
from matching import DetectorBoxes, estimates_for_targets, load_detector_boxes
from object_dataset import ObjectSet, box_geometry, crop_object, load_object_set
from result_files import result_writer
from splits import Split, split_by_drive

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CHECKPOINTS = Path("checkpoints")
BATCH_SIZE = 128


def to_tensors(objects: ObjectSet) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(objects.crops),
        torch.from_numpy(objects.geometry),
        torch.from_numpy(np.log(objects.distances_m)),
    )


def flip_horizontally(crops: torch.Tensor, geometry: torch.Tensor):
    flipped = geometry.clone()
    flipped[:, 0] = 1 - geometry[:, 2]
    flipped[:, 2] = 1 - geometry[:, 0]
    return crops.flip(2), flipped


def augment(crops: torch.Tensor, geometry: torch.Tensor):
    flip = torch.rand(len(crops)) < 0.5
    flipped_crops, flipped_geometry = flip_horizontally(crops[flip], geometry[flip])
    crops, geometry = crops.clone(), geometry.clone()
    crops[flip], geometry[flip] = flipped_crops, flipped_geometry
    brightness = torch.empty(len(crops), 1, 1, 1).uniform_(0.7, 1.3)
    crops = (crops.float() * brightness).clamp(0, 255).to(torch.uint8)
    return crops, geometry


@torch.no_grad()
def mean_relative_error(model: DistanceNet, objects: ObjectSet) -> float:
    model.eval()
    crops, geometry, log_distance = to_tensors(objects)
    errors = []
    for i in range(0, len(crops), BATCH_SIZE * 4):
        predicted = model(
            crops[i : i + BATCH_SIZE * 4].to(DEVICE),
            geometry[i : i + BATCH_SIZE * 4].to(DEVICE),
        )
        errors.append((predicted.cpu() - log_distance[i : i + BATCH_SIZE * 4]).abs())
    return float((torch.cat(errors).exp() - 1).mean())


def validation_errors(model: DistanceNet, val: ObjectSet) -> dict[str, float]:
    return {
        kind: mean_relative_error(model, val.of_kind(kind))
        for kind in TARGET_KINDS
        if kind in val.kinds
    }


def train(
    backbone: str,
    epochs: int,
    train_set: ObjectSet,
    val_set: ObjectSet,
    checkpoint: str,
) -> DistanceNet:
    torch.manual_seed(0)
    model = DistanceNet(backbone).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    steps_per_epoch = -(-len(train_set.distances_m) // BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=epochs * steps_per_epoch
    )
    crops, geometry, log_distance = to_tensors(train_set)
    model.head[-1].bias.data.fill_(log_distance.mean().item())

    best_error, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(crops))
        total_loss = 0.0
        for i in range(0, len(order), BATCH_SIZE):
            batch = order[i : i + BATCH_SIZE]
            batch_crops, batch_geometry = augment(crops[batch], geometry[batch])
            predicted = model(batch_crops.to(DEVICE), batch_geometry.to(DEVICE))
            loss = (predicted - log_distance[batch].to(DEVICE)).abs().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(batch)

        # Cars outnumber pedestrians, so pick the epoch by the mean of the two errors
        errors = validation_errors(model, val_set)
        val_error = float(np.mean(list(errors.values())))
        print(
            f"{backbone} epoch {epoch:2d}: train loss {total_loss / len(order):.4f}, "
            + ", ".join(f"val {k} {e * 100:.1f}%" for k, e in errors.items()),
            flush=True,
        )
        if val_error < best_error:
            best_error = val_error
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    CHECKPOINTS.mkdir(exist_ok=True)
    torch.save(best_state, CHECKPOINTS / f"{checkpoint}.pt")
    return model


@torch.no_grad()
def predict_frame(
    model: DistanceNet, image: Image.Image, boxes: list[tuple[Box2D, str]]
) -> np.ndarray:
    """Distances for (box, kind) pairs found in one image."""
    if not boxes:
        return np.empty(0, dtype=np.float32)
    crops = torch.from_numpy(np.stack([crop_object(image, box) for box, _ in boxes]))
    geometry = torch.from_numpy(
        np.stack([box_geometry(box, image.size, kind) for box, kind in boxes])
    )
    return model(crops.to(DEVICE), geometry.to(DEVICE)).exp().cpu().numpy()


def evaluate_with_boxes(
    model: DistanceNet,
    name: str,
    frames: list[str],
    source: DetectorBoxes | None,
) -> None:
    with result_writer(name) as writer:
        for warmup, frame in enumerate([frames[0], *frames]):
            targets = [obj for obj in load_objects(frame) if is_target(obj)]
            detections = source.in_frame(frame) if source else []
            found = detections if source else targets
            boxes = [(f.box, f.kind) for f in found]
            image = Image.open(image_path(frame)).convert("RGB")
            start = time.perf_counter()
            estimated = predict_frame(model, image, boxes)
            elapsed_ms = (time.perf_counter() - start) * 1000
            if warmup == 0:
                continue
            if source is None:
                writer.add(frame, elapsed_ms, targets, list(estimated))
                continue
            writer.add(
                frame,
                source.latency_ms[frame] + elapsed_ms,
                targets,
                estimates_for_targets(targets, detections, estimated),
            )


def evaluate_on_test(
    model: DistanceNet, backbone: str, split: Split, sources: list[DetectorBoxes]
) -> None:
    model.eval()
    frames = sorted(split.test)
    evaluate_with_boxes(model, f"own_{backbone}", frames, None)
    for source in sources:
        evaluate_with_boxes(model, f"own_{backbone}@{source.name}", frames, source)


def load_trained(backbone: str, checkpoint: str | None = None) -> DistanceNet:
    model = DistanceNet(backbone).to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINTS / f"{checkpoint or backbone}.pt"))
    return model.eval()


@torch.no_grad()
def print_errors_by_distance(name: str, model: DistanceNet, objects: ObjectSet) -> None:
    crops, geometry, _ = to_tensors(objects)
    predicted = torch.cat(
        [
            model(crops[i : i + 512].to(DEVICE), geometry[i : i + 512].to(DEVICE)).cpu()
            for i in range(0, len(crops), 512)
        ]
    )
    errors = predicted.exp().numpy() - objects.distances_m
    bands = []
    for low, high in ((0, 15), (15, 30), (30, 80)):
        near = (objects.distances_m >= low) & (objects.distances_m < high)
        bands.append(f"{low}-{high} m {np.abs(errors[near]).mean():.2f}")
    print(
        f"{name:38s} MAE {np.abs(errors).mean():.2f} m, bias {errors.mean():+.2f} m "
        f"({', '.join(bands)})"
    )


def train_on_sim(backbones: list[str], epochs: int) -> None:
    from sim_dataset import load_sim_object_set, split_by_scenario

    objects = load_sim_object_set()
    split = split_by_scenario(objects)
    train_set, val_set = objects.in_frames(split.train), objects.in_frames(split.val)
    test_set = objects.in_frames(split.test)
    for backbone in backbones:
        sim_model = train(backbone, epochs, train_set, val_set, f"sim_{backbone}")
        sim_model.eval()
        kitti_model = load_trained(backbone)
        for kind in TARGET_KINDS:
            of_kind = test_set.of_kind(kind)
            print_errors_by_distance(
                f"KITTI-trained {backbone} {kind}", kitti_model, of_kind
            )
            print_errors_by_distance(
                f"sim-trained {backbone} {kind}", sim_model, of_kind
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "backbones",
        nargs="+",
        choices=["geometry", "mobilenet", "resnet18", "resnet50"],
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument(
        "--sim",
        action="store_true",
        help="train and test on MetaDrive frames instead of KITTI",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="skip training and evaluate the saved checkpoints",
    )
    args = parser.parse_args()
    if args.sim:
        train_on_sim(args.backbones, args.epochs)
        return

    split = split_by_drive()
    sources = load_detector_boxes(split.val)
    if args.evaluate_only:
        for backbone in args.backbones:
            evaluate_on_test(load_trained(backbone), backbone, split, sources)
        return

    objects = load_object_set()
    train_set, val_set = objects.in_frames(split.train), objects.in_frames(split.val)
    for backbone in args.backbones:
        start = time.perf_counter()
        model = train(backbone, args.epochs, train_set, val_set, backbone)
        print(f"{backbone}: trained in {(time.perf_counter() - start) / 60:.1f} min")
        evaluate_on_test(model, backbone, split, sources)


if __name__ == "__main__":
    main()
