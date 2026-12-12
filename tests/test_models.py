"""
Tests for Model Architectures
===============================
Smoke tests: verify each model produces correct output shape.
"""

import pytest
import torch

from src.models.cnn import EndoscopyCNN
from src.models.mlp import EndoscopyMLP
from src.models.mobilenet import EndoscopyMobileNet
from src.models.efficientnet import EndoscopyEfficientNet
from src.models.vit import EndoscopyViT
from src.models.ensemble import EnsembleModel


NUM_CLASSES = 9
BATCH_SIZE = 2
IMAGE_SIZE = 224


@pytest.fixture
def dummy_input():
    return torch.randn(BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE)


class TestCNN:
    def test_output_shape(self, dummy_input):
        model = EndoscopyCNN(num_classes=NUM_CLASSES)
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        assert output.shape == (BATCH_SIZE, NUM_CLASSES)

    def test_different_num_classes(self, dummy_input):
        for nc in [2, 5, 8, 9]:
            model = EndoscopyCNN(num_classes=nc)
            model.eval()
            with torch.no_grad():
                output = model(dummy_input)
            assert output.shape == (BATCH_SIZE, nc)


class TestMLP:
    def test_output_shape(self, dummy_input):
        model = EndoscopyMLP(num_classes=NUM_CLASSES, image_size=IMAGE_SIZE)
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        assert output.shape == (BATCH_SIZE, NUM_CLASSES)


class TestMobileNet:
    def test_output_shape(self, dummy_input):
        model = EndoscopyMobileNet(num_classes=NUM_CLASSES, pretrained=False)
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        assert output.shape == (BATCH_SIZE, NUM_CLASSES)

    def test_freeze_unfreeze(self):
        model = EndoscopyMobileNet(num_classes=NUM_CLASSES, pretrained=False)
        model.freeze_backbone()
        frozen_count = sum(1 for p in model.parameters() if not p.requires_grad)
        assert frozen_count > 0

        model.unfreeze_backbone()
        frozen_count = sum(1 for p in model.parameters() if not p.requires_grad)
        assert frozen_count == 0


class TestEfficientNet:
    def test_output_shape(self, dummy_input):
        model = EndoscopyEfficientNet(num_classes=NUM_CLASSES, pretrained=False)
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        assert output.shape == (BATCH_SIZE, NUM_CLASSES)


class TestViT:
    def test_output_shape(self, dummy_input):
        model = EndoscopyViT(num_classes=NUM_CLASSES, pretrained=False)
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        assert output.shape == (BATCH_SIZE, NUM_CLASSES)


class TestEnsemble:
    def test_output_shape(self, dummy_input):
        m1 = EndoscopyCNN(num_classes=NUM_CLASSES)
        m2 = EndoscopyCNN(num_classes=NUM_CLASSES)
        ensemble = EnsembleModel([m1, m2], weights=[0.5, 0.5])
        ensemble.eval()
        with torch.no_grad():
            output = ensemble(dummy_input)
        assert output.shape == (BATCH_SIZE, NUM_CLASSES)

    def test_predict(self, dummy_input):
        m1 = EndoscopyCNN(num_classes=NUM_CLASSES)
        m2 = EndoscopyCNN(num_classes=NUM_CLASSES)
        ensemble = EnsembleModel([m1, m2], weights=[0.5, 0.5])
        predicted, confidence = ensemble.predict(dummy_input)
        assert predicted.shape == (BATCH_SIZE,)
        assert confidence.shape == (BATCH_SIZE,)
        assert (confidence >= 0).all() and (confidence <= 1).all()
