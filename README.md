
# GI Vision
### Deep Learning-Based Detection and Classification of Gastrointestinal Diseases from Endoscopic Images

GI Vision is a research-oriented deep learning project designed to classify gastrointestinal conditions from endoscopic images using computer vision and explainable AI techniques.

## Project Overview

The project explores automated classification of nine gastrointestinal image categories using image preprocessing, feature extraction, machine learning and deep learning techniques.

## Disease Categories

The system uses the following nine classes:

1. Antral Gastritis
2. Colitis
3. Erosive Antral Gastritis
4. Esophagitis
5. Hiatus Hernia
6. Normal
7. Pangastritis
8. Portal Gastropathy (PGP)
9. Ulcer

## Methodology

The research workflow includes:

- Endoscopic image ingestion and preprocessing.
- Image resizing and normalization.
- Feature extraction using EfficientNetV2-S.
- SMOTE-based balancing of training embeddings.
- Classification using a multilayer perceptron (MLP).
- Evaluation using accuracy, precision, recall, F1-score and confusion matrices.
- Explainability using Gradient-weighted Class Activation Mapping (Grad-CAM).

## Model Configurations

The experimental comparison includes six configuration labels:

- CNN
- MLP
- MobileNet
- EfficientNet
- Vision Transformer (ViT)
- Ensemble

**Implementation note:** In the current active training pipeline, these configurations use the same EfficientNetV2-S embeddings and MLP classification head, with different random seeds. They should not be interpreted as six independently implemented backbone experiments. The ensemble implementation exists separately and is not invoked by the active training pipeline.

## Explainable AI

GI Vision includes Grad-CAM visualization to highlight image regions contributing to a model prediction.

The web application provides prediction visualization and a Grad-CAM overlay for qualitative interpretation.

## Project Structure

```text
ENDOSCOPY-MINOR-PROJECT/
│
├── api/
├── configs/
├── docker/
├── notebooks/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── pipelines/
│   └── training/
│
├── tests/
├── webapp/
│   ├── static/
│   └── templates/
│
├── materials_and_methods.md
├── requirements.txt
├── dvc.yaml
├── evaluate_test.py
└── run_gradcam.py
```

## Technologies Used

- Python
- PyTorch
- EfficientNetV2-S
- Scikit-learn
- Imbalanced-learn (SMOTE)
- OpenCV
- Grad-CAM
- Flask
- HTML, CSS and JavaScript
- Git and GitHub
- Docker
- DVC

## Installation

Clone the repository:

```bash
git clone https://github.com/suhanigawate08/GI-Vision-Disease-Detection.git
cd GI-Vision-Disease-Detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Privacy

The original endoscopic image dataset is private and is not distributed through this repository.

Model checkpoints, private datasets, credentials and training outputs are excluded from Git tracking.

Access to the dataset is restricted to authorized research use.

## Evaluation

The project uses:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix

Results should be interpreted according to the implemented training and evaluation pipeline.

## Research Objective

The objective is to explore deep learning-based gastrointestinal disease classification and improve interpretability through visual explanations.

## Disclaimer

GI Vision is an academic research prototype. It is not a clinically validated diagnostic system and must not replace professional medical examination or diagnosis.

## Author

**Suhani Gawate**

B.Tech – Computer Science and Medical Engineering

Faculty of Engineering and Technology

Adani Institute of Higher Education and Research

---

**Project:** GI Vision – Gastrointestinal Disease Detection and Classification
