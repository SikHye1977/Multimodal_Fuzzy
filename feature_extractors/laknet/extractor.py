"""Frozen official StarLKNet-small backbone + global average pooling.

No public pretrained checkpoint has been obtained for this backbone. Random
initialization is available ONLY with explicit allow_random=True for smoke tests.
"""
import importlib.util
import logging
from pathlib import Path
import sys

import torch
from PIL import Image
from torchvision import transforms as T


def _backbone_class():
    if importlib.util.find_spec("mmcv") is None:
        runtime = Path(__file__).resolve().parents[1] / "results/palm_runtime"
        if not (runtime / "mmcv").is_dir():
            raise ImportError("Install laknet/requirements-smoke.txt into feature_extractors/results/palm_runtime")
        sys.path.insert(0, str(runtime))
    from .vendor.backbones.starlknet import StarLKNet
    return StarLKNet


class LaKNetExtractor:
    output_dim = 512
    input_size = 224

    def __init__(self, checkpoint=None, device="cpu", *, allow_random=False, seed=17):
        if checkpoint is None and not allow_random:
            raise ValueError("LaKNet needs trained weights; use allow_random=True ONLY for a structural smoke test")
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        backbone = _backbone_class()
        # Preserve the caller's RNG state; make smoke-test initialization repeatable.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = backbone(arch="small", out_indices=(3,))
            if self.checkpoint is None:
                previous_disable = logging.root.manager.disable
                logging.disable(logging.CRITICAL)
                try:
                    self.model.init_weights()
                finally:
                    logging.disable(previous_disable)
            else:
                state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
                state = state.get("state_dict", state)
                state = {k.removeprefix("module."): v for k, v in state.items()}
                if any(k.startswith("backbone.") for k in state):
                    state = {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}
                self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        # Upstream train()/eval() do not return self: never assign model = model.eval().
        self.model.eval()
        self.model.requires_grad_(False)
        self.weight_status = "random_untrained_smoke_only" if checkpoint is None else "user_supplied_checkpoint"
        # Official SCUT1100 inference recipe; not fitted on the downloaded dataset.
        self.preprocess = T.Compose([
            T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(self.input_size), T.ToTensor(),
            T.Normalize(mean=[0.288] * 3, std=[0.264] * 3),
        ])

    def prepare(self, image):
        if not isinstance(image, Image.Image):
            with Image.open(image) as source:
                image = source.convert("RGB")
        else:
            image = image.convert("RGB")
        tensor = self.preprocess(image)
        if tensor.shape != (3, self.input_size, self.input_size) or not torch.isfinite(tensor).all():
            raise ValueError("Invalid LaKNet input")
        return tensor

    @torch.inference_mode()
    def extract_batch(self, images):
        if not images:
            raise ValueError("images must not be empty")
        batch = torch.stack([self.prepare(im) for im in images]).to(self.device)
        maps = self.model(batch)[-1]
        raw = maps.mean(dim=(2, 3))
        # Untrained gating + uncalibrated BN can produce tiny finite activations.
        # Accumulate norms in float64 to avoid float32 square-underflow. This is
        # output normalization only; the backbone itself still runs in float32.
        norms = torch.linalg.vector_norm(raw.double(), dim=1, keepdim=True)
        if raw.shape != (len(images), self.output_dim) or not torch.isfinite(raw).all() or not torch.isfinite(norms).all() or (norms <= 0).any():
            raise RuntimeError("LaKNet returned invalid or zero features")
        self.last_feature_map_shape = tuple(maps.shape)
        self.last_raw_norms = norms[:, 0].cpu().numpy()
        return (raw.double() / norms).float().cpu().numpy()

    def extract(self, image):
        return self.extract_batch([image])[0]
