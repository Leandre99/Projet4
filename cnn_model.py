import numpy as np
import torch, torch.nn as nn

class CharCNN(nn.Module):
    def __init__(self, n_classes=11):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(blk(1, 32), blk(32, 32), nn.MaxPool2d(2),
                               blk(32, 64), blk(64, 64), nn.MaxPool2d(2))
        self.c = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
                               nn.Dropout(0.4), nn.Linear(128, n_classes))
    def forward(self, x):
        return self.c(self.f(x))

def to_tensor(X):
    return torch.tensor(X, dtype=torch.float32).unsqueeze(1) / 255.0

def cnn_scores(model, X):
    model.eval()
    with torch.no_grad():
        return model(to_tensor(X)).numpy()

def cnn_predict(model, X):
    return cnn_scores(model, X).argmax(1)
