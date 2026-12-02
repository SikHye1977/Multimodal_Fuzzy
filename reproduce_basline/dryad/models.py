"""Paper-family encoders plus equally trained single-modality controls."""
import math
import torch
from torch import nn
from reproduce_basline.models import NeuralHash, LinearHash, mdh_loss, fit_pca

NEURAL = ("mdh_fca", "mdh_bla", "gmu_mdh", "face_mdh", "finger_mdh")
FITTED = ("itq", "pca_sign")
FIXED = ("raw_face", "raw_finger", "random_projection")
METHODS = NEURAL + FITTED + FIXED


class UnimodalHash(nn.Module):
    def __init__(self, method, classes, hidden=512):
        super().__init__()
        self.method = method
        self.project = nn.Sequential(nn.Linear(512, 1024), nn.ReLU(), nn.Linear(1024, hidden), nn.ReLU())
        self.hash = nn.Linear(hidden, 512)
        self.classifier = nn.Linear(512, classes)
        self.register_buffer("beta", torch.tensor(1.))

    def forward(self, face, finger):
        x = face if self.method == "face_mdh" else finger
        return self.hash(self.project(x * math.sqrt(512)))


def build(method, classes, seed):
    if method in ("face_mdh", "finger_mdh"):
        return UnimodalHash(method, classes)
    if method in NEURAL:
        return NeuralHash(method, classes)
    return LinearHash(method, max(seed, 0) if method == "itq" else 614)
