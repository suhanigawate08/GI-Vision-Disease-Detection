"""Grad-CAM++ explainability module for endoscopy classification.
Integrates lesion segmentation (binary masks) and produces:
- original image
- segmentation mask (if available)
- Grad‑CAM++ heatmap
- lesion‑focused overlay (heatmap × mask) over original image
"""

import os
import torch
import numpy as np
from PIL import Image
from matplotlib import cm

# Local import of segmentation helper (returns binary mask as numpy array)
from . import segmentation


def _preprocess_tensor(tensor, mean, std):
    """Denormalize a tensor image to [0,1] range and convert to numpy HWC."""
    rgb = (tensor * std + mean).clamp(0, 1).detach()
    return rgb.permute(1, 2, 0).cpu().numpy()


def generate_gradcam(
    model,
    dataloader,
    class_names,
    num_samples=2,
    save_dir="results/result_gradcam",
    device="cpu",
):
    """Generate Grad‑CAM++ visualisations for *exactly* ``num_samples`` images per class.

    The function:
    1. Collects ``num_samples`` images for each class from ``dataloader``.
    2. For each image it runs a forward‑backward pass, computes Grad‑CAM++ weights,
       creates the heatmap, multiplies it by the segmentation mask (if any) and
       saves four PNGs (original, mask, gradcam, lesion‑focused overlay).
    3. All outputs are stored in ``save_dir/<class_name>/``.
    """
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    # ------------------------------------------------------------------
    # 1️⃣ Gather ``num_samples`` images per class
    # ------------------------------------------------------------------
    samples_per_class = {i: [] for i in range(len(class_names))}
    with torch.no_grad():
        for imgs, targets in dataloader:
            for img, tgt in zip(imgs, targets):
                idx = tgt.item()
                if len(samples_per_class[idx]) < num_samples:
                    samples_per_class[idx].append(img)
            if all(len(v) >= num_samples for v in samples_per_class.values()):
                break

    # Normalisation constants used throughout the project
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    # ------------------------------------------------------------------
    # 2️⃣ Process each collected sample
    # ------------------------------------------------------------------
    for class_idx, img_list in samples_per_class.items():
        class_name = class_names[class_idx]
        class_dir = os.path.join(save_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)

        for s_idx, img_tensor in enumerate(img_list):
            try:
                # Move to device and enable gradient tracking
                input_tensor = img_tensor.unsqueeze(0).to(device)
                input_tensor.requires_grad_(True)

                # ------- Identify the correct target layer (last Conv2d) -------
                backbone = getattr(model, "backbone", model)
                conv_layers = [m for m in backbone.modules() if isinstance(m, torch.nn.Conv2d)]
                if not conv_layers:
                    raise RuntimeError("No Conv2d layers found in model.")
                target_layer = conv_layers[-1]

                # ------- Hooks to capture activations & grads -------
                activations = None
                grads = None

                def forward_hook(module, inp, out):
                    nonlocal activations
                    activations = out

                def backward_hook(module, grad_in, grad_out):
                    nonlocal grads
                    grads = grad_out[0]

                f_handle = target_layer.register_forward_hook(forward_hook)
                b_handle = target_layer.register_full_backward_hook(backward_hook)

                # ------- Forward pass & obtain predicted class -------
                model.zero_grad(set_to_none=True)
                out = model(input_tensor)
                pred_class = out.argmax(dim=1).item()

                # ------- Backward pass for Grad‑CAM++ (retain graph) -------
                out[:, pred_class].sum().backward(retain_graph=True)

                # Remove hooks
                f_handle.remove()
                b_handle.remove()

                # ------- Compute Grad‑CAM++ weights -------
                # grads: [1, C, H, W]; activations: same shape
                grads_sq = grads.pow(2)
                grads_cube = grads_sq * grads
                sum_activ = activations.pow(2).sum(dim=(2, 3), keepdim=True)
                eps = 1e-8
                alphas = grads_sq / (2 * grads_sq + sum_activ * grads_cube + eps)
                alphas = alphas * torch.relu(grads)
                weights = alphas.sum(dim=(2, 3), keepdim=True)

                # ------- Build the CAM -------
                cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
                cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
                cam_resized = torch.nn.functional.interpolate(
                    cam, size=(img_tensor.shape[1], img_tensor.shape[2]),
                    mode='bilinear', align_corners=False
                )
                cam_np = cam_resized.squeeze().detach().cpu().numpy()
                cam_np = cam_np - cam_np.min()
                cam_np = cam_np / (cam_np.max() + 1e-8)

                # ------- Prepare visual assets -------
                # Original image (de‑normalized)
                rgb_np = _preprocess_tensor(img_tensor, mean.cpu(), std.cpu())
                base_img = Image.fromarray((rgb_np * 255).astype(np.uint8))

                # Heatmap (standard Grad‑CAM++)
                heatmap = cm.get_cmap("jet")(cam_np)[:, :, :3]
                heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8))
                heatmap_img = heatmap_img.resize(base_img.size, Image.Resampling.BILINEAR)
                overlay = Image.blend(base_img.convert("RGBA"), heatmap_img.convert("RGBA"), alpha=0.45)

                # ------- Segmentation mask (if available) -------
                # ------- Segmentation mask (generated via Otsu) -------
                # Generate binary mask from the original image using the lightweight Otsu method
                mask_img = segmentation.generate_mask(base_img)
                # Ensure mask matches image size (resize if needed)
                if mask_img.size != base_img.size:
                    mask_img = mask_img.resize(base_img.size, Image.Resampling.NEAREST)
                # Lesion‑focused heatmap = cam * mask (scaled to [0,1])
                lesion_cam = cam_np * (np.array(mask_img) / 255.0)
                lesion_heat = cm.get_cmap("jet")(lesion_cam)[:, :, :3]
                lesion_heat_img = Image.fromarray((lesion_heat * 255).astype(np.uint8))
                lesion_heat_img = lesion_heat_img.resize(base_img.size, Image.Resampling.BILINEAR)
                lesion_overlay = Image.blend(base_img.convert("RGBA"), lesion_heat_img.convert("RGBA"), alpha=0.45)

                # ------- Save files -------
                base_img.save(os.path.join(class_dir, f"sample_{s_idx+1}_original.png"))
                if mask_img is not None:
                    mask_img.save(os.path.join(class_dir, f"sample_{s_idx+1}_mask.png"))
                overlay.convert("RGB").save(os.path.join(class_dir, f"sample_{s_idx+1}_gradcam.png"))
                if lesion_overlay is not None:
                    lesion_overlay.convert("RGB").save(os.path.join(class_dir, f"sample_{s_idx+1}_lesion_overlay.png"))

            except Exception as exc:
                print(f"Error processing class {class_name} sample {s_idx+1}: {exc}")
