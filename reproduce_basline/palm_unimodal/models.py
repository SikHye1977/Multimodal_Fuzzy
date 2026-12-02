"""Every model accepts exactly ONE modality; IDs are never forward inputs."""
import hashlib
import math

import torch
from torch import nn

from reproduce_basline.dcca_fusion.models import DCCAFusionHash, ModelConfig


CONDITIONS = {
    'pp_single': ('palmprint', 'single'),
    'pv_single': ('palmvein', 'single'),
    'pp_concat_control': ('palmprint', 'concat'),
    'pv_concat_control': ('palmvein', 'concat'),
    'pp_gated_control': ('palmprint', 'gated'),
    'pv_gated_control': ('palmvein', 'gated'),
}


class SingleHash(nn.Module):
    """One 512->128->32 projection, then the same 32->512->512 hash head."""
    def __init__(self, classes):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 32))
        self.hidden = nn.Sequential(nn.Linear(32, 512), nn.ReLU())
        self.hash = nn.Linear(512, 512)
        self.classifier = nn.Linear(512, classes)
        self.register_buffer('beta', torch.tensor(1.))

    def forward(self, embedding):
        if embedding.ndim != 2 or embedding.shape[1] != 512:
            raise ValueError('Expected one [batch,512] modality embedding')
        return self.hash(self.hidden(self.projection(embedding * math.sqrt(512))))


class SameInputHash(nn.Module):
    """Exact fusion architecture/parameter count, two branches of ONE input.

    Independent branch weights see the same palmprint OR the same palm-vein
    vector. DCCA is absent: this is a capacity control, not multimodal fusion.
    """
    def __init__(self, fusion, classes):
        super().__init__()
        self.core = DCCAFusionHash(ModelConfig(fusion=fusion, classes=classes))

    @property
    def classifier(self):
        return self.core.classifier

    @property
    def beta(self):
        return self.core.beta

    def forward(self, embedding):
        return self.core(embedding, embedding)


def build(condition, classes):
    if condition not in CONDITIONS or classes < 2:
        raise ValueError('Invalid condition/classes')
    _, kind = CONDITIONS[condition]
    return SingleHash(classes) if kind == 'single' else SameInputHash(kind, classes)


def input_from_bank(bank, condition, stage):
    if stage not in ('e', 'q'):
        raise ValueError('Expected enrollment e or query q')
    modality, _ = CONDITIONS[condition]
    return bank[stage + ('f' if modality == 'palmprint' else 'p')]


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    return dict(training_parameters=total,
                inference_parameters=total-sum(p.numel() for p in model.classifier.parameters()))
