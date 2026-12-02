"""Matched architectures: the only within-fusion ablation is the CCA weight."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from reproduce_basline.models import check_inputs, mdh_loss
from .cca import dcca_loss

CONDITIONS = {
    'A_concat': ('concat', False), 'B_concat_dcca': ('concat', True),
    'C_gated': ('gated', False), 'D_gated_dcca': ('gated', True),
}


@dataclass(frozen=True)
class ModelConfig:
    fusion: str = 'concat'
    projection_hidden: int = 128
    projection_dim: int = 32
    hash_hidden: int = 512
    classes: int = 89


class DCCAFusionHash(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.fusion not in ('concat', 'gated'):
            raise ValueError('Unknown fusion')
        if min(config.projection_hidden, config.projection_dim, config.hash_hidden, config.classes) < 1:
            raise ValueError('All dimensions must be positive')
        self.config, self.method = config, 'projection_'+config.fusion
        def branch():
            return nn.Sequential(nn.Linear(512, config.projection_hidden), nn.GELU(),
                                 nn.Linear(config.projection_hidden, config.projection_dim))
        self.face, self.finger = branch(), branch()
        width = config.projection_dim
        if config.fusion == 'gated':
            self.gate = nn.Sequential(nn.Linear(2*width, width), nn.GELU(),
                                      nn.Linear(width, width), nn.Sigmoid())
        self.fuse = nn.Sequential(nn.Linear(2*width if config.fusion == 'concat' else width,
                                           config.hash_hidden), nn.ReLU())
        self.hash = nn.Linear(config.hash_hidden, 512)
        self.classifier = nn.Linear(512, config.classes)
        self.register_buffer('beta', torch.tensor(1.))

    def project(self, face, finger):
        check_inputs(face, finger)
        return self.face(face*math.sqrt(512)), self.finger(finger*math.sqrt(512))

    def forward_details(self, face, finger):
        u, v = self.project(face, finger)
        joined, gate = torch.cat((u, v), dim=1), None
        if self.config.fusion == 'gated':
            gate = self.gate(joined)
            z = gate*u+(1-gate)*v
        else:
            z = joined
        return dict(raw=self.hash(self.fuse(z)), face=u, finger=v, gate=gate)

    def forward(self, face, finger):
        # No batch statistics, canonical fitting, enrolled vectors or ID input.
        return self.forward_details(face, finger)['raw']

    def configuration(self):
        return asdict(self.config)


def objective(model, output, labels, cca_weight, ridge, components,
              quantization_weight=.01, balance_weight=.01):
    if not math.isfinite(cca_weight) or cca_weight < 0:
        raise ValueError('Invalid CCA weight')
    base, parts = mdh_loss(model, output['raw'], labels,
                          quantization_weight, balance_weight)
    if cca_weight:
        cca = dcca_loss(output['face'], output['finger'], ridge, components)
    else:
        # Same diagnostic computation for controls, with no gradient influence.
        with torch.no_grad():
            cca = dcca_loss(output['face'], output['finger'], ridge, components)
    total = base+cca_weight*cca
    return total, dict(**parts, hash_loss=base, cca_loss=cca,
                       cca_correlation=-cca, cca_weighted=cca_weight*cca)
