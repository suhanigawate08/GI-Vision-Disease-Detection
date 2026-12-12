import os
import torch
import yaml

from src.data.preprocessing import get_transforms, get_dataloaders
from src.training.trainer import get_model
from src.evaluation.explainability import generate_gradcam


def main():
    config_path = "configs/config.yaml"

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    class_names = cfg["data"]["class_names"]
    print(f"Classes ({len(class_names)}): {class_names}")

    if len(class_names) != 9:
        raise ValueError(
            f"Expected exactly 9 classes, but found {len(class_names)}: {class_names}"
        )

    print("Creating dataloaders...")
    transforms_dict = get_transforms(config_path)
    loaders = get_dataloaders(config_path, transforms_dict)

    test_loader = loaders.get("test")
    if test_loader is None:
        raise RuntimeError("Test loader not found!")

    model_cfg = cfg["model"]

    print(f"Building model: {model_cfg['name']}")

    model = get_model(
        model_name=model_cfg["name"],
        num_classes=9,
        pretrained=model_cfg["pretrained"],
    )

    ckpt_dir = cfg["callbacks"]["checkpoint"]["dir"]
    best_path = os.path.join(ckpt_dir, "best_model.pth")

    if not os.path.exists(best_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {os.path.abspath(best_path)}"
        )

    print(f"Loading checkpoint: {best_path}")

    checkpoint = torch.load(
        best_path,
        map_location=device,
        weights_only=False
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'model_state_dict'."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    # Set output directory for Grad-CAM results
    save_dir = os.path.abspath(
        os.path.join("results", "result_gradcam")
    )
    os.makedirs(save_dir, exist_ok=True)

    print(f"Grad-CAM output directory: {save_dir}")

    print("Generating Grad-CAM overlays...")

    generate_gradcam(
        model=model,
        dataloader=test_loader,
        class_names=class_names,
        num_samples=2,
        save_dir=save_dir,
        device=device,
    )

    generated_files = os.listdir(save_dir)

    print("Grad-CAM generation finished!")
    print(f"Generated files: {len(generated_files)}")

    for filename in generated_files:
        print(os.path.join(save_dir, filename))


if __name__ == "__main__":
    main()