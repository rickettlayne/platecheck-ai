"""ResNet-18 appearance classifier: preprocessing, checkpoints, and prediction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from src.dataset import ROOT, model_crop

MODEL_DIR = ROOT / "models"
WEIGHTS_FILE = "appearance.pt"
METADATA_FILE = "appearance.json"


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """ImageNet ResNet-18 with a frozen feature extractor and a new trainable head."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def eval_transform(settings: dict) -> transforms.Compose:
    """Resize the confirmed crop and apply the pretrained model's normalization."""
    size = settings["image_size"]
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(settings["normalize_mean"], settings["normalize_std"]),
    ])


def train_transform(settings: dict) -> transforms.Compose:
    """Training-only modest rotation and brightness changes, then evaluation steps."""
    return transforms.Compose([
        transforms.RandomRotation(settings["augment_rotation_degrees"]),
        transforms.ColorJitter(brightness=settings["augment_brightness"]),
        eval_transform(settings),
    ])


def save_checkpoint(model: nn.Module, metadata: dict, directory: Path = MODEL_DIR) -> None:
    """Save the head's state dictionary and the metadata needed to reproduce predictions."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / WEIGHTS_FILE)
    (directory / METADATA_FILE).write_text(json.dumps(metadata, indent=2))


@dataclass
class Prediction:
    """One appearance prediction; score is the softmax value for `label`."""
    label: str
    score: float
    acceptable_score: float


def owner_pass_threshold(path: Path = ROOT / "config/appearance-standards.json") -> float | None:
    """The owner's appearance pass mark (0-1), or None to use the trained threshold."""
    try:
        value = json.loads(Path(path).read_text()).get("pass_threshold")
    except (OSError, ValueError):
        return None
    if isinstance(value, (int, float)) and 0 <= value <= 1:
        return float(value)
    return None


class AppearanceModel:
    """A loaded checkpoint plus its frozen preprocessing and threshold."""

    def __init__(self, directory: Path = MODEL_DIR):
        directory = Path(directory)
        weights, meta_path = directory / WEIGHTS_FILE, directory / METADATA_FILE
        if not weights.is_file() or not meta_path.is_file():
            raise FileNotFoundError("Model not trained")
        self.metadata = json.loads(meta_path.read_text())
        for key in ("classes", "positive_class", "threshold", "preprocessing", "model_version"):
            if key not in self.metadata:
                raise ValueError(f"Model metadata is missing '{key}'. Retrain the model.")
        threshold = self.metadata["threshold"]
        if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
            raise ValueError("Model threshold must be between 0 and 1. Retrain the model.")
        self.classes = self.metadata["classes"]
        self.positive_index = self.classes.index(self.metadata["positive_class"])
        self.trained_threshold = float(threshold)
        # The owner can set the pass mark in config/appearance-standards.json.
        owner = owner_pass_threshold()
        self.threshold = self.trained_threshold if owner is None else owner
        self.threshold_source = ("owner setting" if owner is not None
                                 else self.metadata.get("threshold_source", "trained"))
        self.version = self.metadata["model_version"]
        self.model = build_model(len(self.classes), pretrained=False)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval()
        self.transform = eval_transform(self.metadata["preprocessing"])

    @torch.no_grad()
    def acceptable_scores(self, images: list[Image.Image]) -> list[float]:
        """Softmax scores for the acceptable class, for already-cropped RGB images."""
        batch = torch.stack([self.transform(image.convert("RGB")) for image in images])
        probabilities = torch.softmax(self.model(batch), dim=1)
        return probabilities[:, self.positive_index].tolist()

    @torch.no_grad()
    def feature_maps(self, image: Image.Image) -> torch.Tensor:
        """ResNet-18 layer4 activations (512 x 7 x 7) for an already-cropped image."""
        net = self.model
        x = self.transform(image.convert("RGB")).unsqueeze(0)
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        return net.layer4(net.layer3(net.layer2(net.layer1(x))))[0]

    def features(self, image: Image.Image) -> list[float]:
        """The 512 pooled features the head classifies, for an already-cropped image."""
        return self.feature_maps(image).mean(dim=(1, 2)).tolist()

    def review_map(self, image: Image.Image):
        """Class activation map: where the features push the score toward review.

        With a linear head on global-average-pooled features this is exact (Zhou et
        al., 2016): each 7 x 7 cell's contribution to the review-minus-acceptable logit.
        Returns a 7 x 7 list of values scaled to 0-1.
        """
        maps = self.feature_maps(image)
        weights = self.model.fc.weight.detach()
        direction = weights[1 - self.positive_index] - weights[self.positive_index]
        cam = torch.einsum("c,chw->hw", direction, maps).clamp(min=0)
        peak = float(cam.max())
        return (cam / peak if peak > 0 else cam).tolist()

    def predict(self, image: Image.Image, crop: dict | None = None) -> Prediction:
        """Classify one photo; without a crop, the egg bite is found automatically."""
        score = self.acceptable_scores([model_crop(image, crop)])[0]
        other = self.classes[1 - self.positive_index]
        if score >= self.threshold:
            return Prediction(self.metadata["positive_class"], score, score)
        return Prediction(other, 1 - score, score)
