"""Frozen CompNet wrapper. Uses the official getFeatureCode, not class logits."""
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T

from .vendor.compnet import compnet
from .vendor.dataset import NormSingleROI


class CompNetExtractor:
    output_dim = 512
    input_size = 128

    def __init__(self, checkpoint=None, device="cpu"):
        self.device = torch.device(device)
        self.checkpoint = Path(checkpoint or Path(__file__).parent / "weights/net_params_tongji_600.pth")
        # Tensor-only deserialization; do not execute pickle objects from downloaded weights.
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        classes = state["arclayer.weight"].shape[0]
        self.model = compnet(num_classes=classes)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.preprocess = T.Compose([
            T.Resize(self.input_size), T.ToTensor(), NormSingleROI(outchannels=1),
        ])
        self.weight_status = "pretrained_tongji" if checkpoint is None else "user_supplied_checkpoint"

    def prepare(self, image):
        if not isinstance(image, Image.Image):
            with Image.open(image) as source:
                image = source.convert("L")
        else:
            image = image.convert("L")
        if image.width != image.height:
            raise ValueError("CompNet requires a square palm ROI; no implicit stretch/crop is applied")
        tensor = self.preprocess(image)
        if tensor.shape != (1, self.input_size, self.input_size) or not torch.isfinite(tensor).all():
            raise ValueError("Invalid CompNet ROI: expected finite, nonempty grayscale input")
        return tensor

    @torch.inference_mode()
    def extract_batch(self, images):
        if not images:
            raise ValueError("images must not be empty")
        batch = torch.stack([self.prepare(im) for im in images]).to(self.device)
        features = self.model.getFeatureCode(batch)
        if features.shape != (len(images), self.output_dim) or not torch.isfinite(features).all():
            raise RuntimeError("CompNet returned invalid features")
        if not torch.allclose(features.norm(dim=1), torch.ones(len(images), device=self.device), atol=1e-5):
            raise RuntimeError("CompNet features must be unit normalized")
        return features.cpu().numpy()

    def extract(self, image):
        return self.extract_batch([image])[0]
