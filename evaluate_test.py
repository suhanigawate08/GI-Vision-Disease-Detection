import os
import torch
import yaml
import numpy as np
from src.data.preprocessing import get_transforms, get_dataloaders
from src.training.trainer import get_model
from src.evaluation.metrics import evaluate_model, plot_confusion_matrix, plot_roc_curves
from src.evaluation.explainability import generate_gradcam

def main():
    config_path = "configs/config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    class_names = cfg["data"]["class_names"]
    print(f"Class names ({len(class_names)}): {class_names}")
    
    print("Creating dataloaders...")
    transforms_dict = get_transforms(config_path)
    loaders = get_dataloaders(config_path, transforms_dict)
    test_loader = loaders.get("test")
    if test_loader is None:
        print("Error: Test loader not found!")
        return
        
    model_cfg = cfg["model"]
    print(f"Building model: {model_cfg['name']}")
    model = get_model(
        model_name=model_cfg["name"],
        num_classes=model_cfg["num_classes"],
        pretrained=model_cfg["pretrained"],
    )
    
    ckpt_dir = cfg["callbacks"]["checkpoint"]["dir"]
    best_path = f"{ckpt_dir}/best_model.pth"
    print(f"Loading checkpoint from: {best_path}")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model = model.to(device)
    
    print("Evaluating model on test set...")
    eval_results = evaluate_model(
        model=model,
        dataloader=test_loader,
        class_names=class_names,
        device=device,
        save_dir="results",
    )
    
    print("Generating plots...")
    plot_confusion_matrix(
        eval_results["labels"],
        eval_results["predictions"],
        class_names,
        save_path="results/confusion_matrix.png",
    )
    auc_scores = plot_roc_curves(
        eval_results["labels"],
        eval_results["probabilities"],
        class_names,
        save_path="results/roc_curves.png",
    )
    
    print("\nEvaluation completed!")
    print(f"Test Accuracy: {eval_results['accuracy']:.4f}")
    f1_score = eval_results.get('f1', eval_results.get('f1_macro', 0.0))
    print(f"Test F1: {f1_score:.4f}")

if __name__ == "__main__":
    main()
