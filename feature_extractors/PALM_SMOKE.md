# CompNet / LaKNet palm feature smoke test

This test imports two independent feature extractors and feeds real palm ROI
images to them. It does not train a model, evaluate recognition or BCH recovery,
or measure multimodal complementarity.

## Models and weight status

| Model | Input | Feature | Weights |
| --- | --- | --- | --- |
| CompNet | grayscale 128 × 128 | official `getFeatureCode`, 512D, unit L2 norm | author's Tongji 600-class checkpoint, strictly loaded |
| LaKNet (`StarLKNet`, `arch='small'` upstream) | RGB 224 × 224 | final 512 × 7 × 7 feature map → global average pooling → L2 normalization | **no trained checkpoint obtained; random initialization for smoke only** |

The input palm-vein images are stored as RGB but contain equal grayscale channels.
No extra learned 512D projection is attached. CompNet's identity classifier is
loaded to validate the full checkpoint, but is not used for embedding extraction.

CompNet preprocessing follows the author's inference path: grayscale, resize
to 128, tensor conversion, standardize non-black pixels using `NormSingleROI`.
The wrapper accepts square ROIs and rejects nonsquare images rather than silently
distorting them.

LaKNet preprocessing follows the pinned SCUT1100 inference configuration: RGB,
bicubic resize to 256, center crop to 224, normalize using mean 0.288/std 0.264.
These constants were **not** estimated on the downloaded dataset. The backbone
and BaseBackbone source files are unchanged. A small local registry replaces
importing the entire AGVBench training framework; real MMCV layers are used.
StarMix augmentation is not applied during inference.

With random weights and uncalibrated batch normalization, LaKNet produces very
small raw activations. A float32 squared norm underflowed in the initial check;
the wrapper therefore accumulates the final L2 norm in float64 and converts the
normalized features back to float32. The backbone remains float32. This addresses
numerical normalization only and does **not** make random features trained or
useful for recognition. Zero/nonfinite raw features still cause a failure.

## Run

From the repository root:

```bash
bash feature_extractors/run.sh -u -m feature_extractors.palm_smoke_test
```

The test explicitly opts into random LaKNet initialization. Ordinary use of
`LaKNetExtractor()` raises an error when no checkpoint is supplied. To test trained
weights later, use `--laknet-checkpoint /absolute/path/to/checkpoint.pth`; the
backbone must match the unmerged `small` configuration. State dictionaries load
with `weights_only=True` and strict key checking. `module.` and `backbone.` prefixes
from classification checkpoints are supported; class heads are excluded explicitly.

The existing `feature_extractors/run.sh` environment is used. LaKNet's additional
pure-Python dependencies were installed into a project-local directory, without
replacing the environment's torch/torchvision or changing GPU drivers:

```bash
bash feature_extractors/run.sh -m pip install --target feature_extractors/results/palm_runtime --no-deps -r feature_extractors/laknet/requirements-smoke.txt
```

Existing environment packages also supply NumPy, Pillow, PyYAML, packaging,
platformdirs, OpenCV, torch and torchvision. The successful smoke run used torch
2.5.1+cu121, CPU, two threads; CUDA was unavailable in the process.

CompNet's checkpoint can be retrieved from the public author link recorded in
`compnet/SOURCES.json`, using the existing gdown package:

```bash
bash feature_extractors/run.sh -m gdown 1U4aPSGPMQRXwZanJQbqYDEM5u0OleFhf -O feature_extractors/compnet/weights/net_params_tongji_600.pth
```

## Samples, checks, outputs

The test reads `/home/uxm2/Downloads/multimodal pp and pv.zip` in place. It selects
the `P` palm ROI for people 002, 030, 060, both hands, captures 01 and 02: 12 paired
samples, 24 images total. These are six distinct hands from three real people,
not six people. Capture numbers are not assumed to represent dates or sessions.
Duplicate pixels among these samples cause a failure; raw files are not changed.

Checks cover pinned-source/checkpoint hashes, output shape/dtype/finiteness, unit
L2 norm, repeated-inference agreement, single-vs-batch agreement, nonconstant
outputs across different images, frozen/eval mode, and the missing-weight guard.

Each run creates a fresh ignored directory under `feature_extractors/results/`:

- `summary.json`: weight status, shapes, timings, checks, model provenance.
- `samples.json`: exact ZIP member names, original sizes/modes, file hashes.
- `compnet_embeddings.npy`, `laknet_embeddings.npy`: float32 arrays, `(12,512)`.
- `RESULTS.md`: short Korean result summary.

These samples are only an integration check, not a train/validation/test protocol.
Do not use the random LaKNet outputs for a claim about recognition, BCH recovery,
or modality complementarity. Before the full fusion experiment, acquire trained
LaKNet weights or train the backbone on training identities only, then freeze it.
Also verify the pretrained models' training-data provenance before claiming an
unseen-person evaluation on this downloaded dataset.

## Sources

- CompNet: https://github.com/xuliangcs/compnet
  Revision `664747eef9442aaa58a826b26f1679398f330e49`; upstream CC-BY-NC 4.0
  license included in `compnet/vendor/LICENSE`.
- LaKNet / StarLKNet: https://github.com/Advance-VeinTech-Innovators/AGVBench
  Revision `2e9289081379001b19faf03aad20700db08c9192`; upstream README/setup.py
  declare Apache Software License; no standalone LICENSE was found in that tree.
  Original README and setup metadata are retained.
- Paper: https://arxiv.org/abs/2405.12721

Exact source-file and checkpoint SHA-256 values are recorded in each model's
`SOURCES.json`. Downloaded weights, dependencies, and results remain Git-ignored.
