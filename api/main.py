"""
FastAPI Inference API
======================
POST /predict — accepts image upload, returns predictions + optional GradCAM overlay.
"""

import io
import os
import yaml
import torch
import torch.nn.functional as F
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from torchvision import transforms

from src.training.trainer import get_model


# ── Config ──
def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


cfg = load_config()
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = cfg["data"]["image_size"]
CLASS_NAMES = cfg["data"]["class_names"]
MODEL_PATH = cfg["api"]["model_path"]

# ── Transform ──
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ── App ──
app = FastAPI(
    title="Endoscopy Classification API",
    description="9-class endoscopy image classification with deep learning",
    version="1.0.0",
)

# ── Load model at startup ──
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None


@app.on_event("startup")
def load_model():
    global model
    model_cfg = cfg["model"]
    model = get_model(
        model_name=model_cfg["name"],
        num_classes=model_cfg["num_classes"],
        pretrained=False,
    )
    if os.path.exists(MODEL_PATH):
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=True)
        print(f"✓ Loaded model from {MODEL_PATH}")
    else:
        print(f"⚠ Model checkpoint not found at {MODEL_PATH}.")
    model = model.to(device)
    model.eval()


@app.get("/")
def root():
    return {
        "service": "Endoscopy Classification API",
        "classes": CLASS_NAMES,
        "device": str(device),
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None, "num_classes": len(CLASS_NAMES)}


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 5):
    """
    Predict endoscopy image class.

    - **file**: Image file (JPEG/PNG)
    - **top_k**: Number of top predictions to return (default: 5)
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if file.content_type not in ["image/jpeg", "image/png", "image/jpg", "image/bmp", "image/tiff"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}.",
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        img_tensor = transform(image).unsqueeze(0).to(device)

        model.eval()
        with torch.no_grad():
            output = model(img_tensor)
            probs = F.softmax(output, dim=1)

        top_k = min(top_k, len(CLASS_NAMES))
        top_probs, top_indices = probs.topk(top_k, dim=1)

        predictions = []
        for prob, idx in zip(top_probs[0], top_indices[0]):
            predictions.append({
                "class": CLASS_NAMES[idx.item()],
                "confidence": round(prob.item(), 4),
            })

        return JSONResponse(content={
            "success": True,
            "predicted_class": predictions[0]["class"],
            "confidence": predictions[0]["confidence"],
            "top_predictions": predictions,
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    api_cfg = cfg.get("api", {})
    uvicorn.run(
        "api.main:app",
        host=api_cfg.get("host", "0.0.0.0"),
        port=api_cfg.get("port", 8000),
        reload=True,
    )
