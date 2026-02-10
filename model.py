import torch.nn as nn
from torchvision import models

#(The Neural Network)
#This modifies a standard architecture to handle 13 #input channels.

def get_model(num_classes=10):
    model = models.resnet50(weights=None)
    # Change input layer from 3 to 13 channels
    model.conv1 = nn.Conv2d(13, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # Change output layer to 10 classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model