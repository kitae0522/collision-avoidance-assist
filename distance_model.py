import torch
from torch import nn
from torchvision import models

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
GEOMETRY_FEATURES = 7  # box position and size, then is-pedestrian


def image_backbone(name: str) -> tuple[nn.Module, int]:
    if name == "mobilenet":
        net = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
        net.classifier = nn.Identity()
        return net, 576
    if name == "resnet18":
        net = models.resnet18(weights="IMAGENET1K_V1")
        net.fc = nn.Identity()
        return net, 512
    if name == "resnet50":
        net = models.resnet50(weights="IMAGENET1K_V2")
        net.fc = nn.Identity()
        return net, 2048
    raise ValueError(name)


class DistanceNet(nn.Module):
    def __init__(self, backbone: str):
        super().__init__()
        self.uses_image = backbone != "geometry"
        if self.uses_image:
            self.image, image_features = image_backbone(backbone)
        else:
            image_features = 0
        self.geometry = nn.Sequential(
            nn.Linear(GEOMETRY_FEATURES, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU()
        )
        self.head = nn.Sequential(
            nn.Linear(image_features + 64, 128), nn.ReLU(), nn.Linear(128, 1)
        )
        self.register_buffer("mean", IMAGENET_MEAN)
        self.register_buffer("std", IMAGENET_STD)

    def forward(self, crops: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        features = [self.geometry(geometry)]
        if self.uses_image:
            pixels = (crops.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
            features.append(self.image(pixels))
        return self.head(torch.cat(features, dim=1)).squeeze(1)
