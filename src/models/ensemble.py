import torch
from torch import nn


class EnsembleModel(nn.Module):
    def __init__(self, models, weights=None):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.weights = weights or [1 / len(models)] * len(models)

    def forward(self, x):
        return sum(weight * model(x) for weight, model in zip(self.weights, self.models))

    def predict(self, x):
        probabilities = torch.softmax(self(x), dim=1)
        confidence, predicted = probabilities.max(dim=1)
        return predicted, confidence