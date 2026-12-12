"""Dataset loading with augmentation and train-only balanced sampling."""

from pathlib import Path
import yaml
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from .ingestion import build_manifest, compute_class_weights, stratified_split


class ImageDataset(Dataset):
    def __init__(self, manifest, transform):
        self.manifest = manifest.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        row = self.manifest.iloc[index]
        image = Image.open(row.filepath).convert("RGB")
        return self.transform(image), int(row.label)


def get_transforms(config_path="configs/config.yaml"):
    with open(config_path, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    size = cfg["data"]["image_size"]
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return {
        "train": transforms.Compose([transforms.Resize((size, size)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(10), transforms.ToTensor(), normalize]),
        "val": transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), normalize]),
        "test": transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), normalize]),
    }


def get_dataloaders(config_path="configs/config.yaml", transforms_dict=None):
    with open(config_path, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    names = cfg["data"]["class_names"]
    manifest = build_manifest(cfg["data"]["root_dir"], names)
    ratios = cfg["data"]["split_ratios"]
    train, val, test = stratified_split(manifest, ratios["train"], ratios["val"], ratios["test"], seed=cfg["project"]["seed"])
    tx = transforms_dict or get_transforms(config_path)
    weights = train["label"].map(compute_class_weights(train)).to_numpy()
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), replacement=True)
    common = {"batch_size": cfg["data"]["batch_size"], "num_workers": 0}
    return {
        "train": DataLoader(ImageDataset(train, tx["train"]), sampler=sampler, **common),
        "val": DataLoader(ImageDataset(val, tx["val"]), shuffle=False, **common),
        "test": DataLoader(ImageDataset(test, tx["test"]), shuffle=False, **common),
    }