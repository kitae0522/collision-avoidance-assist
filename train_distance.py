import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from car_dataset import CarSet, box_geometry, crop_car, load_cars
from distance_model import DistanceNet
from kitti import image_path, is_clear_car, load_objects
from matching import DetectorBoxes, estimates_for_cars, load_detector_boxes
from result_files import result_writer
from splits import Split, split_by_drive

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CHECKPOINTS = Path("checkpoints")
BATCH_SIZE = 128


def to_tensors(cars: CarSet) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(cars.crops),
        torch.from_numpy(cars.geometry),
        torch.from_numpy(np.log(cars.distances_m)),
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
def mean_relative_error(model: DistanceNet, cars: CarSet) -> float:
    model.eval()
    crops, geometry, log_distance = to_tensors(cars)
    errors = []
    for i in range(0, len(crops), BATCH_SIZE * 4):
        predicted = model(
            crops[i : i + BATCH_SIZE * 4].to(DEVICE),
            geometry[i : i + BATCH_SIZE * 4].to(DEVICE),
        )
        errors.append((predicted.cpu() - log_distance[i : i + BATCH_SIZE * 4]).abs())
    return float((torch.cat(errors).exp() - 1).mean())


def train(
    backbone: str, epochs: int, train_cars: CarSet, val_cars: CarSet
) -> DistanceNet:
    torch.manual_seed(0)
    model = DistanceNet(backbone).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    steps_per_epoch = -(-len(train_cars.distances_m) // BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=epochs * steps_per_epoch
    )
    crops, geometry, log_distance = to_tensors(train_cars)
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

        val_error = mean_relative_error(model, val_cars)
        print(
            f"{backbone} epoch {epoch:2d}: train loss {total_loss / len(order):.4f}, "
            f"val relative error {val_error * 100:.1f}%",
            flush=True,
        )
        if val_error < best_error:
            best_error = val_error
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    CHECKPOINTS.mkdir(exist_ok=True)
    torch.save(best_state, CHECKPOINTS / f"{backbone}.pt")
    return model


@torch.no_grad()
def predict_frame(model: DistanceNet, image: Image.Image, boxes) -> np.ndarray:
    if not boxes:
        return np.empty(0, dtype=np.float32)
    crops = torch.from_numpy(np.stack([crop_car(image, box) for box in boxes]))
    geometry = torch.from_numpy(
        np.stack([box_geometry(box, image.size) for box in boxes])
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
            cars = [obj for obj in load_objects(frame) if is_clear_car(obj)]
            detections = source.in_frame(frame) if source else []
            boxes = [d.box for d in detections] if source else [c.box for c in cars]
            image = Image.open(image_path(frame)).convert("RGB")
            start = time.perf_counter()
            estimated = predict_frame(model, image, boxes)
            elapsed_ms = (time.perf_counter() - start) * 1000
            if warmup == 0:
                continue
            true_m = [car.distance_m for car in cars]
            if source is None:
                writer.add(frame, elapsed_ms, true_m, list(estimated))
                continue
            writer.add(
                frame,
                source.latency_ms[frame] + elapsed_ms,
                true_m,
                estimates_for_cars(cars, detections, estimated),
            )


def evaluate_on_test(
    model: DistanceNet, backbone: str, split: Split, sources: list[DetectorBoxes]
) -> None:
    model.eval()
    frames = sorted(split.test)
    evaluate_with_boxes(model, f"own_{backbone}", frames, None)
    for source in sources:
        evaluate_with_boxes(model, f"own_{backbone}@{source.name}", frames, source)


def load_trained(backbone: str) -> DistanceNet:
    model = DistanceNet(backbone).to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINTS / f"{backbone}.pt"))
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "backbones",
        nargs="+",
        choices=["geometry", "mobilenet", "resnet18", "resnet50"],
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="skip training and evaluate the saved checkpoints",
    )
    args = parser.parse_args()

    split = split_by_drive()
    sources = load_detector_boxes(split.val)
    if args.evaluate_only:
        for backbone in args.backbones:
            evaluate_on_test(load_trained(backbone), backbone, split, sources)
        return

    cars = load_cars()
    train_cars, val_cars = cars.subset(split.train), cars.subset(split.val)
    for backbone in args.backbones:
        start = time.perf_counter()
        model = train(backbone, args.epochs, train_cars, val_cars)
        print(f"{backbone}: trained in {(time.perf_counter() - start) / 60:.1f} min")
        evaluate_on_test(model, backbone, split, sources)


if __name__ == "__main__":
    main()
