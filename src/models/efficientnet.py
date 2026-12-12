from src.training.trainer import EndoscopyClassifier


class EndoscopyEfficientNet(EndoscopyClassifier):
    def __init__(self, num_classes=9, pretrained=False, **kwargs):
        super().__init__(num_classes=num_classes, model_name="efficientnet", pretrained=pretrained, **kwargs)