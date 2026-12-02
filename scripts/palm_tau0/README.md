# LaKNet training and independent τ=0 baselines

This experiment first trains the official LaKNet/StarLKNet-small palm-vein
backbone, freezes a validation-selected checkpoint, and evaluates it alongside
the already trained CompNet palmprint extractor. There is no fusion and no
learned threshold, centering, PCA, hashing head, or additional projection.

## Protocol

- Source: `/home/uxm2/Downloads/multimodal pp and pv.zip`, read directly; raw data unchanged.
- Use only `P` palm ROIs, matched by person, hand, and capture number.
- 98 actual people, 196 hands, 1,960 original paired ROIs. Remove the union of
  exact-pixel duplicates across either modality, leaving 1,954 paired ROIs.
  Connected components prevent transitive duplicate leakage.
- Person-disjoint split: 58 TRAIN, 20 VAL, 20 TEST; seed 17. Both hands and all
  captures of a person stay in the same split. Hand identity, not person identity,
  is the recognition target; the two hands are not treated as two people.
- For each VAL/TEST hand: randomly select five distinct enrollment captures;
  use every remaining capture individually as a query. Seed 101 fixes this plan.
  Capture numbers are not interpreted as sessions/dates.
- TRAIN images alone update LaKNet parameters and batch-normalization statistics.
  VAL selects weights. TEST metrics are computed only after selection is locked.
  CompNet uses the author's external Tongji weights; overlap of external training
  identities with this download has not been independently established.

## Training recipe

- Official unmodified `StarLKNet(arch='small')`, 12,256,256 backbone parameters.
- Final 512-channel feature map → global average pooling → Linear(512,116).
  The linear identity classifier is discarded for feature extraction.
- Cross-entropy; SGD lr 0.01, momentum 0.9, weight decay 0.0001; cosine LR schedule;
  gradient-norm clipping at 5. Batch size 32, 100-epoch cap.
- Conservative random ROI crop: scale 0.8–1.0, aspect 0.9–1.1, bicubic 224×224.
  No mirroring or StarMix. Normalize with the pinned SCUT1100 configuration's
  mean 0.288/std 0.264; do not estimate statistics using held-out people.
- Every five epochs evaluate VAL cosine EER with five-image enrollment and
  single-image queries. Select minimum EER; break ties by genuine–impostor cosine
  separation. Epoch 0 is diagnostic only and cannot be selected.
- Early stopping after six validation checks without improvement, provided at
  least 30 epochs have completed. No tuning against TEST or choosing weights by
  training accuracy. This is one seed/split, an initial baseline rather than a
  multi-seed generalization claim.

The backbone is the published architecture, but this is **not** a reproduction
of the paper's full training setup or reported performance: dataset, class count,
augmentation, training budget, clipping, and person-disjoint selection differ.

## Binary evaluation

For each modality independently, normalize each extracted embedding to unit L2
norm, average five enrollment embeddings, then apply `b_j = 1[x_j >= 0]`.
Apply the same τ=0 rule to each single query embedding. This is a sign of a mean
embedding, not a majority vote over five bitstrings. A positive normalization
of the enrollment mean does not alter its signs.

Report cosine similarity and empirical EER, 512-bit Hamming mean/std/quantiles,
genuine ≤32 rate (and its complement FRR32), different-person ≤32 rate (FAR32),
and same-person/opposite-hand comparisons separately. Inspect bit balance,
variable coordinates, unique enrollment codes, and all-zero/all-one probes so
collapsed codes cannot be mistaken for high recognition performance.

Run the existing BCH(t=32) on **all** enrollment–query combinations; compare its
output to the registered bits only after decoding. Report exact registered-bit
reconstruction, returned candidates, and wrong candidates separately. This is
not a complete FE.Gen/Rep cryptographic key experiment or a security proof.

## Commands

Run from the repository root using the existing extractor environment:

```bash
bash feature_extractors/run.sh -u -m scripts.palm_tau0.run --device cuda
```

The GPU must be accessible to the process. A read-only check showed that NVML/
`nvidia-smi` reports a driver/library mismatch while PyTorch CUDA can nevertheless
execute real forward/backward steps on the RTX 3060. No driver changes were made.

Small end-to-end integration check (not a performance result):

```bash
bash feature_extractors/run.sh -m unittest scripts.palm_tau0.test_protocol
bash feature_extractors/run.sh -u -m scripts.palm_tau0.run --smoke --device cuda --epochs 2 --eval-every 1 --batch-size 16
```

Resume an interrupted run from its last validation checkpoint:

```bash
bash feature_extractors/run.sh -u -m scripts.palm_tau0.run --resume /absolute/path/to/run --device cuda
```

Resume requires unchanged data and training source. Completed results are never
overwritten. `--device cpu` is available but substantially slower.

## Outputs

Each run has an isolated directory in `feature_extractors/results/`:

- `config.json`, `provenance.json`, `source/`: settings, archive/source hashes,
  and exact source snapshot.
- `dataset_audit.json`, `manifest.json`, `split.json`, `plans.json`: duplicates,
  image provenance, person splits, and registration/query indices.
- `training.log`, `training_history.json`, `status.json`: progress and ETA.
- `best_backbone.pt`: trained backbone compatible with `LaKNetExtractor(path)`.
- `training_last.pt`: optimizer/head/backbone/scheduler state for continuation.
- `best_validation.json`, `selection_locked.json`: checkpoint selection evidence.
- `compnet_embeddings.npz`, `laknet_embeddings.npz`: 512D features and row metadata.
- `test/{palmprint,palmvein}/metrics.json`: independent τ=0 and actual BCH results.
- `final_results.json`, `REPORT.md`: final comparison, automatically generated
  after training. Dataset caches, weights and outputs remain Git-ignored.

Feature arrays and `private_codes.npz` are research artifacts, not public helper
information. Only the sketch is stored in `public_sketch.npz`.
