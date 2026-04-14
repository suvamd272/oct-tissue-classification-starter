import torch.nn as nn
from torchvision import models


def get_model(num_classes=4):
    model = models.resnet18(pretrained=True)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
