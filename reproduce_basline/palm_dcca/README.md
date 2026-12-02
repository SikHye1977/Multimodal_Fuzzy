# Paired palmprint / palm-vein DCCA comparison

Run from the project root:

```bash
bash feature_extractors/run.sh -m reproduce_basline.palm_dcca.run --check-only
bash feature_extractors/run.sh -m unittest reproduce_basline.palm_dcca.test_protocol reproduce_basline.dcca_fusion.test_experiment
bash feature_extractors/run.sh -m reproduce_basline.palm_dcca.run --smoke
bash feature_extractors/run.sh -m reproduce_basline.palm_dcca.run
```

Uses frozen CompNet and trained LaKNet embeddings from
`feature_extractors/results/palm_tau0_20261130_162649`. No image changes,
extractor training, package installation, or GPU is needed. CPU progress and ETA
are printed; outputs are timestamped under `reproduce_basline/results`.

Four conditions use the existing `dcca_fusion/models.py` without changing the
network or objective: Concat, Concat+DCCA, Gated, Gated+DCCA. Each modality is
projected 512→128(GELU)→32, then fusion→512(ReLU)→512→sign at zero. DCCA is an
additional training loss on the two 32D projections, not an inference layer.
Legacy internal variables `face/finger` mean palmprint/palmvein in this runner.

The 98 real people are split 58/20/20 using the exact split used to train LaKNet.
Both hands remain in one split. Same person+hand+capture filenames are paired;
this does not establish simultaneous acquisition. Six duplicate pairs were
previously removed. Frozen caches contain 1,954 paired palm ROIs. Registration
averages five unit embeddings per modality **before** projection/fusion; every
remaining single capture is a query. No registration/query overlap. No stored
tau or per-user learned model. Classification labels are training targets only.

Default: seeds 17/29/43, 100 epochs, Adam lr .001, weight decay 1e-5, 4 rounds per
epoch of 32 hands per batch (registration+one query each), MDH quantization and
balance weights .01, beta schedule 1/2/5/10. DCCA ridge .001; all 32 components.
Positive lambda candidates .01/.1/1 plus zero controls: 24 total fits. Identical
initial weights and sampled batches within each fusion/seed. Checkpoints are
selected on VAL: guarded macro hand recovery ≤32, then lower genuine HD/EER.
Guards: FAR≤.001, impostor mean HD≥96, ≥256 variable bits, constant acceptance≤.01.
One positive lambda per fusion is selected across validation seeds. Epoch zero
is diagnostic only. `selection_complete.json` freezes choices before any TEST
metrics/correlations. Twelve selected endpoints undergo actual BCH t=32 decoding.

Correlation analysis:

- Fit canonical directions using only the 1,159 paired TRAIN images; freeze them.
- Compute signed Pearson correlations along those directions for VAL/TEST.
  The primary scalar averages all 32 components on 399 held-out paired images;
  query-only (199), top-five TRAIN directions, and 40 hand means are also saved.
- A dimension-matched linear reference uses separate TRAIN PCA32 on each raw
  embedding and TRAIN regularized CCA32, with no neural training.
- Compare 100 whole-person derangements, keeping hand/capture where available;
  compare 100 within-hand nonzero capture shifts. Removed duplicate captures use
  the nearest available donor capture in the former diagnostic.
- Bootstrap 20 TEST people as clusters 500 times. Hands/captures are not treated
  as independent people. Between-seed SD is not a person-generalization CI.

Recovery: 40 enrolled hands vs 199 queries: 199 genuine, 7,562 different-person,
199 same-person other-hand comparisons. BCH reconstructs bits from query+sketch
only; enrolled bits are used afterwards to score exact equality. This is not a
full FE test or a public-helper security proof. Constant guesses and one fixed
random different-person replacement per genuine query are limited probes.

Report `comparison.json`, `aggregate.json`, `linear_correlation_reference.json`,
and each endpoint's `correlation.json`/`metrics.json`. Checkpoints, private codes,
sketches, input/source hashes, and source snapshots stay local and Git-ignored.
CompNet external pretraining-person overlap remains independently unverified.
