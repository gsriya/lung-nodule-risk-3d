"""Small 3D CNN for nodule malignancy, plus a size/density baseline (a stand-in for clinical size-based models)."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

class Nodule3DCNN(nn.Module):
    def __init__(self, width=8, p_drop=0.3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(),
                                 nn.Conv3d(o, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(), nn.MaxPool3d(2))
        self.features = nn.Sequential(block(1, width), block(width, 2 * width), block(2 * width, 4 * width))
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(p_drop), nn.Linear(4 * width, 1))

    def forward(self, x):            # x: (B, 1, 28, 28, 28)
        return self.head(self.features(x)).squeeze(1)   # logits

def size_features(x, thr=0.5):
    """Hand-made features like a clinician's: solid volume (voxels above threshold), central density, spread."""
    c = x[:, 10:18, 10:18, 10:18]
    vol = (x > thr).reshape(len(x), -1).sum(1)
    core = (c > thr).reshape(len(x), -1).sum(1)
    return np.stack([np.log1p(vol), np.log1p(core), c.reshape(len(x), -1).mean(1), x.reshape(len(x), -1).std(1)], 1)

def fit_baseline(x_train, y_train):
    return LogisticRegression(max_iter=1000, class_weight="balanced").fit(size_features(x_train), y_train)
