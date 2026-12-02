"""Adapted MDH/GMU encoders and PCA-ITQ; all forwards return 512 real logits.

These are representation baselines, not complete replications of the source
authentication systems. See SOURCES.json for the retained and replaced parts.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

NEURAL = ("mdh_fca", "mdh_bla", "gmu_mdh")
FITTED = ("pca_sign", "itq")
FIXED = ("raw_face", "raw_finger", "random_projection")
METHODS = NEURAL + FITTED + FIXED


def check_inputs(face, finger):
    if face.ndim != 2 or face.shape != finger.shape or face.shape[1] != 512:
        raise ValueError("Expected two matching [batch,512] embedding arrays")


class NeuralHash(nn.Module):
    def __init__(self, method, classes, hidden=512, gmu_width=64,
                 input_scale=math.sqrt(512)):
        super().__init__()
        if method not in NEURAL:
            raise ValueError(method)
        self.method, self.input_scale = method, input_scale
        width = {"mdh_fca": 1024, "mdh_bla": 64, "gmu_mdh": gmu_width}[method]
        self.face = nn.Linear(512, width)
        self.finger = nn.Linear(512, width)
        if method == "gmu_mdh":
            # GMU: tanh modality branches, sigmoid gate from the original inputs.
            self.gate = nn.Linear(1024, width)
            fusion_dim = width
        else:
            fusion_dim = 2 * width if method == "mdh_fca" else width ** 2
        self.fuse = nn.Sequential(nn.Linear(fusion_dim, hidden), nn.ReLU())
        self.hash = nn.Linear(hidden, 512)
        self.classifier = nn.Linear(512, classes)  # Training only; no ID input.
        self.register_buffer("beta", torch.tensor(1.))

    def forward(self, face, finger):
        check_inputs(face, finger)
        face, finger = face * self.input_scale, finger * self.input_scale
        if self.method == "gmu_mdh":
            f, p = self.face(face).tanh(), self.finger(finger).tanh()
            gate = self.gate(torch.cat((face, finger), -1)).sigmoid()
            z = gate * f + (1 - gate) * p
        else:
            f, p = F.relu(self.face(face)), F.relu(self.finger(finger))
            z = (torch.cat((f, p), -1) if self.method == "mdh_fca"
                 else (f[:, :, None] * p[:, None, :]).flatten(1))
        return self.hash(self.fuse(z))


def mdh_loss(model, raw, labels, quantization_weight=.01, balance_weight=.01):
    """MDH Eqs. (2)-(6), with optimizer weight decay supplying L2 regularization.

    E2 and E3 SUM over batch members, exactly as written in the paper. E3 is
    per-SAMPLE bit balance, not per-coordinate population balance or entropy.
    There is deliberately no t, genuine-distance, or impostor-margin loss.
    """
    soft = torch.tanh(model.beta * raw)
    ce = F.cross_entropy(model.classifier(soft), labels)
    quantization = -soft.square().sum() / soft.shape[1]
    balance = soft.mean(1).square().sum()
    total = ce + quantization_weight * quantization + balance_weight * balance
    return total, dict(ce=ce, quantization=quantization, balance=balance)


@torch.no_grad()
def fit_pca(x, dimensions=512):
    """Centered PCA fitted exclusively to a fixed TRAIN calibration pool."""
    if x.ndim != 2 or len(x) <= dimensions or x.shape[1] < dimensions:
        raise ValueError("PCA requires more training samples than output dimensions")
    x = x.to(dtype=torch.float64, device="cpu")
    mean = x.mean(0)
    centered = x - mean
    values, vectors = torch.linalg.eigh(centered.T @ centered / (len(x) - 1))
    projection = vectors[:, -dimensions:].flip(1)
    # Resolve the arbitrary eigenvector sign reproducibly.
    largest = projection.abs().argmax(0)
    signs = projection[largest, torch.arange(dimensions)].sign()
    projection *= signs
    retained = values[-dimensions:].clamp_min(0).sum() / values.clamp_min(0).sum().clamp_min(1e-30)
    return mean, projection, float(retained)


@torch.no_grad()
def itq_step(projected, rotation):
    """One exact alternating B/R step of min ||B - V R||_F^2, R.T R = I."""
    binary = 2 * (projected @ rotation >= 0).to(projected.dtype) - 1
    u, _, vh = torch.linalg.svd(projected.T @ binary, full_matrices=False)
    return u @ vh


class LinearHash(nn.Module):
    def __init__(self, method, seed=17):
        super().__init__()
        if method not in FITTED + FIXED:
            raise ValueError(method)
        self.method = method
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("mean", torch.zeros(1024))
        self.register_buffer("projection", torch.randn(1024, 512, generator=generator) / math.sqrt(1024))
        self.register_buffer("rotation", torch.eye(512))

    def forward(self, face, finger):
        check_inputs(face, finger)
        if self.method == "raw_face":
            return face
        if self.method == "raw_finger":
            return finger
        x = torch.cat((face, finger), -1)
        return ((x - self.mean) @ self.projection) @ self.rotation

    @torch.no_grad()
    def set_pca(self, mean, projection):
        self.mean.copy_(mean.to(self.mean))
        self.projection.copy_(projection.to(self.projection))
        self.rotation.copy_(torch.eye(512, device=self.rotation.device))

    @torch.no_grad()
    def fit_itq(self, x, iterations, seed, callback=None):
        # CPU float64 gives a stable, deterministic Procrustes solution.
        v = (x.double().cpu() - self.mean.double().cpu()) @ self.projection.double().cpu()
        generator = torch.Generator().manual_seed(seed)
        rotation, _ = torch.linalg.qr(torch.randn(512, 512, generator=generator, dtype=torch.float64))
        history = []
        for step in range(iterations + 1):
            if step:
                rotation = itq_step(v, rotation)
            error = float((1 - (v @ rotation).abs()).square().mean())
            history.append(dict(iteration=step, quantization_mse=error))
            if callback:
                callback(step, iterations, error)
        self.rotation.copy_(rotation.to(self.rotation))
        return history
