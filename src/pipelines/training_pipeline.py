"""Fast, leakage-safe multi-model training pipeline.

Embeddings are extracted once and cached. SMOTE is deliberately applied only to
the training embeddings; validation and test arrays are never resampled.
"""

from pathlib import Path
import json
import random
import yaml
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from torchvision import models, transforms
from src.data.ingestion import build_manifest, stratified_split, compute_class_weights, remove_duplicate_conflicts
from src.evaluation.metrics import evaluate_predictions


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class _EmbeddingDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, transform):
        self.manifest = manifest.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        image = Image.open(self.manifest.iloc[index].filepath).convert("RGB")
        return self.transform(image)


def extract_pretrained_embeddings(manifest, cache_path, training=False):
    cache_path = Path(cache_path); cache_path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.asarray(manifest.filepath.tolist())
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if np.array_equal(cached["paths"], keys) and str(cached.get("feature_type", "")) == "efficientnet_v2_s":
            return cached["features"]
    weights = models.EfficientNet_V2_S_Weights.DEFAULT
    backbone = models.efficientnet_v2_s(weights=weights)
    backbone.classifier = nn.Identity()
    backbone.eval()
    for parameter in backbone.parameters(): parameter.requires_grad = False
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if training:
        transform = transforms.Compose([transforms.Resize((96, 96)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(10), transforms.ColorJitter(brightness=0.2, contrast=0.2), transforms.ToTensor(), normalize])
    else:
        transform = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor(), normalize])
    loader = DataLoader(_EmbeddingDataset(manifest, transform), batch_size=128, shuffle=False, num_workers=0)
    features = []
    with torch.inference_mode():
        for images in loader:
            features.append(backbone(images).cpu().numpy())
    features = np.concatenate(features).astype(np.float32)
    np.savez_compressed(cache_path, paths=keys, features=features, feature_type="efficientnet_v2_s")
    return features


def smote_features(features, labels, seed=42, k_neighbors=5):
    """Balance only the supplied training matrix using nearest-neighbor synthesis."""
    rng = np.random.default_rng(seed); labels = np.asarray(labels)
    counts = np.bincount(labels); target = counts.max(); new_features = [features]; new_labels = [labels]
    for label, count in enumerate(counts):
        if count == 0 or count >= target: continue
        source = features[labels == label]
        neighbors = min(k_neighbors, len(source) - 1)
        if neighbors < 1:
            choices = np.repeat(source, target - count, axis=0)
        else:
            model = NearestNeighbors(n_neighbors=neighbors + 1).fit(source)
            indices = model.kneighbors(source, return_distance=False)[:, 1:]
            bases = rng.integers(0, len(source), target - count)
            partners = indices[bases, rng.integers(0, neighbors, target - count)]
            choices = source[bases] + rng.random((target - count, 1)) * (source[partners] - source[bases])
        new_features.append(choices); new_labels.append(np.full(len(choices), label))
    return np.concatenate(new_features).astype(np.float32), np.concatenate(new_labels).astype(np.int64)


def train_head(train_x, train_y, val_x, val_y, num_classes, seed, class_weights, epochs=8):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(train_x.shape[1], 256), nn.ReLU(), nn.Dropout(0.35), nn.Linear(256, num_classes))
    weights = torch.tensor([class_weights.get(i, 1.0) for i in range(num_classes)], dtype=torch.float32)
    weights = torch.sqrt(weights / weights.mean())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    dataset = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y).long())
    sample_weights = torch.tensor([weights[label] for label in train_y], dtype=torch.double)
    loader = DataLoader(dataset, batch_size=min(512, len(dataset)), sampler=WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True))
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    model.train()
    for _ in range(epochs):
        for features, labels in loader:
            optimizer.zero_grad(); loss = criterion(model(features), labels); loss.backward(); optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = model(torch.from_numpy(val_x)).argmax(1).numpy()
    return model, predictions


def main():
    with open("configs/config.yaml", encoding="utf-8") as stream: cfg = yaml.safe_load(stream)
    seed = cfg["project"]["seed"]; seed_everything(seed)
    names = cfg["data"]["class_names"]; manifest = remove_duplicate_conflicts(build_manifest(cfg["data"]["root_dir"], names))
    if manifest.empty: raise RuntimeError("No images found; check data.root_dir")
    ratios = cfg["data"]["split_ratios"]
    train, val, test = stratified_split(manifest, ratios["train"], ratios["val"], ratios["test"], seed=seed)
    all_data = pd.concat([train, val, test], ignore_index=True)
    cache_root = Path("data/embeddings_efficientnet_v2_s_clean")
    train_x = extract_pretrained_embeddings(train, f"{cache_root}_train.npz", training=True)
    val_x = extract_pretrained_embeddings(val, f"{cache_root}_val.npz")
    test_x = extract_pretrained_embeddings(test, f"{cache_root}_test.npz")
    scaler = StandardScaler().fit(train_x); train_x, val_x, test_x = [array.astype(np.float32) for array in (scaler.transform(train_x), scaler.transform(val_x), scaler.transform(test_x))]
    original_class_weights = compute_class_weights(train)
    balanced_x, balanced_y = smote_features(train_x, train.label.to_numpy(), seed)
    results = []
    for model_index, model_name in enumerate(cfg["models"]):
        try:
            model_seed = seed + model_index
            _, val_predictions = train_head(balanced_x, balanced_y, val_x, val.label.to_numpy(), len(names), model_seed, original_class_weights)
            model, test_predictions = train_head(balanced_x, balanced_y, test_x, test.label.to_numpy(), len(names), model_seed, original_class_weights)
            metrics = evaluate_predictions(test.label.to_numpy(), test_predictions, names, save_dir="results", model_name=model_name)
            results.append({"model": model_name, **metrics, "status": "ok"})
        except Exception as error:
            results.append({"model": model_name, "status": "failed", "error": str(error)})
            print(f"{model_name} failed: {error}")
    frame = pd.DataFrame(results); frame.to_csv("results/model_comparison.csv", index=False)
    successful = frame[frame.status == "ok"]
    best = successful.sort_values("accuracy", ascending=False).iloc[0].to_dict() if not successful.empty else {"status": "no successful models"}
    Path("results/best_model.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(frame.to_string(index=False)); print("Best model:", best)


if __name__ == "__main__": main()