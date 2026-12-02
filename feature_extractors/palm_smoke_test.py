"""Small real-image import/inference test, not a biometric performance experiment.

Reads palm ROIs directly from the original ZIP. No source images are modified.
LaKNet is untrained unless --laknet-checkpoint is supplied; it is NEVER silently
treated as a trained recognition model. Run with feature_extractors/run.sh -m ...
"""
import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from feature_extractors.compnet import CompNetExtractor
from feature_extractors.laknet import LaKNetExtractor

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_vendor(name):
    metadata = json.loads((ROOT / name / "SOURCES.json").read_text())
    for item in metadata["files"]:
        if digest(ROOT / name / item["local"]) != item["sha256"]:
            raise RuntimeError(f"Pinned upstream file changed: {name}/{item['local']}")
    return metadata


def read_samples(archive):
    """Three people, two hands, two captures: 12 images per modality.

    These sample identities avoid the duplicate groups in the prior archive audit.
    L/R are different palm identities but still belong to the same person.
    """
    rows, prints, veins = [], [], []
    with ZipFile(archive) as z:
        names = set(z.namelist())
        for user in ("002", "030", "060"):
            for side in ("L", "R"):
                for shot in (1, 2):
                    row = {"person": user, "hand": side, "capture_number": shot}
                    for folder, code, images, label in (
                        ("DB_Print", "P", prints, "palmprint"),
                        ("DB_Vein", "V", veins, "palmvein"),
                    ):
                        member = f"{folder}/{user}/{user}P_{code}{side}{shot:02d}.bmp"
                        if member not in names:
                            raise FileNotFoundError(f"Expected palm ROI is missing: {member}")
                        payload = z.read(member)
                        with Image.open(BytesIO(payload)) as source:
                            source.load()
                            image = source.copy()
                        images.append(image)
                        row[label] = {"member": member, "size": list(image.size), "mode": image.mode,
                                      "sha256": hashlib.sha256(payload).hexdigest()}
                    rows.append(row)
    for label, images in (("palmprint", prints), ("palmvein", veins)):
        pixel_hashes = {hashlib.sha256(im.tobytes()).hexdigest() for im in images}
        if len(pixel_hashes) != len(images):
            raise AssertionError(f"Duplicate pixels in smoke samples: {label}")
    return rows, prints, veins


def test_extractor(name, extractor, images, batch_size, out):
    chunks, times, raw_norms = [], [], []
    start = time.perf_counter()
    for offset in range(0, len(images), batch_size):
        before = time.perf_counter()
        features = extractor.extract_batch(images[offset:offset + batch_size])
        times.append(time.perf_counter() - before)
        chunks.append(features)
        if hasattr(extractor, "last_raw_norms"):
            raw_norms.extend(extractor.last_raw_norms.tolist())
        completed = offset + len(features)
        elapsed = time.perf_counter() - start
        eta = elapsed / completed * (len(images) - completed)
        print(f"[{name}] {completed}/{len(images)} images | {elapsed:.2f}s elapsed | ETA {eta:.2f}s", flush=True)
    features = np.concatenate(chunks)
    elapsed = time.perf_counter() - start
    repeated = extractor.extract_batch(images[:batch_size])
    single = extractor.extract(images[0])
    norms = np.linalg.norm(features.astype(np.float64), axis=1)
    repeat_error = float(np.max(np.abs(features[:len(repeated)] - repeated)))
    batch_single_error = float(np.max(np.abs(features[0] - single)))
    if features.shape != (len(images), 512) or not np.isfinite(features).all():
        raise AssertionError(f"Invalid {name} embeddings")
    np.testing.assert_allclose(norms, 1, atol=1e-5, rtol=0)
    np.testing.assert_allclose(features[:len(repeated)], repeated, atol=2e-5, rtol=0)
    np.testing.assert_allclose(features[0], single, atol=2e-5, rtol=0)
    if float(np.max(np.std(features, axis=0))) <= 1e-7:
        raise AssertionError(f"{name}: different inputs all produced the same feature")
    if any(p.requires_grad for p in extractor.model.parameters()) or extractor.model.training:
        raise AssertionError("Extractor must be frozen in eval mode")
    np.save(out / f"{name}_embeddings.npy", features)
    metadata = {
        "passed": True, "weight_status": extractor.weight_status,
        "device": str(extractor.device), "input_shape": [len(images), *extractor.prepare(images[0]).shape],
        "embedding_shape": list(features.shape), "dtype": str(features.dtype),
        "finite": True, "l2_norm_min": float(norms.min()), "l2_norm_max": float(norms.max()),
        "repeat_max_abs_error": repeat_error, "batch_vs_single_max_abs_error": batch_single_error,
        "input_sensitivity_max_coordinate_std": float(np.std(features, axis=0).max()),
        "frozen_eval": True, "parameters_in_loaded_model": sum(p.numel() for p in extractor.model.parameters()),
        "inference_seconds_for_all_images": elapsed, "seconds_per_image": elapsed / len(images),
        "batch_seconds": times, "checkpoint": str(extractor.checkpoint) if extractor.checkpoint else None,
        "checkpoint_sha256": digest(extractor.checkpoint) if extractor.checkpoint else None,
    }
    if raw_norms:
        metadata.update({"raw_pooled_l2_norm_min": min(raw_norms), "raw_pooled_l2_norm_max": max(raw_norms),
                         "feature_map_shape_for_single_image": list(extractor.last_feature_map_shape),
                         "normalization": "float64 L2 norm accumulation; float32 output"})
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("/home/uxm2/Downloads/multimodal pp and pv.zip"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--compnet-checkpoint", type=Path)
    parser.add_argument("--laknet-checkpoint", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch-size and threads must be positive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    out = args.output or ROOT / "results" / ("palm_smoke_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    # Refuse to overwrite an earlier result.
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    archive_stat_before = args.archive.stat()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    print(f"Output: {out}\nDevice: {device}; torch {torch.__version__}; CUDA available: {torch.cuda.is_available()}", flush=True)
    sources = {name: check_vendor(name) for name in ("compnet", "laknet")}
    samples, prints, veins = read_samples(args.archive)
    (out / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
    print("12 paired samples loaded directly from ZIP (3 people × 2 hands × 2 captures)", flush=True)
    print("CompNet: loading trained Tongji weights", flush=True)
    compnet = CompNetExtractor(args.compnet_checkpoint, device)
    if args.compnet_checkpoint is None and digest(compnet.checkpoint) != sources["compnet"]["checkpoint"]["sha256"]:
        raise AssertionError("CompNet checkpoint checksum changed")
    results = {"compnet": test_extractor("compnet", compnet, prints, args.batch_size, out)}
    del compnet
    # This test explicitly exercises the guard against accidental random extraction.
    try:
        LaKNetExtractor()
    except ValueError:
        guard_passed = True
    else:
        raise AssertionError("LaKNet silently accepted missing trained weights")
    print("LaKNet: " + ("loading supplied checkpoint" if args.laknet_checkpoint else "UNTRAINED random initialization; structure test ONLY"), flush=True)
    laknet = LaKNetExtractor(args.laknet_checkpoint, device, allow_random=args.laknet_checkpoint is None, seed=args.seed)
    results["laknet"] = test_extractor("laknet", laknet, veins, args.batch_size, out)
    after = args.archive.stat()
    if (archive_stat_before.st_size, archive_stat_before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise AssertionError("Source archive changed during test")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "purpose": "import_and_real_image_inference_smoke_test",
        "not_a_biometric_performance_evaluation": True, "training_performed": False,
        "people": 3, "hands": 6, "images_per_modality": 12, "archive": str(args.archive),
        "archive_unchanged_size_and_mtime": True, "sources": sources, "results": results,
        "laknet_requires_checkpoint_by_default": guard_passed, "seed": args.seed,
        "torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "threads": args.threads,
        "total_seconds": time.perf_counter() - started,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["CompNet / LaKNet 소규모 동작 확인", "", "샘플: 실제 3명 × 양손 × 2회 = 모달리티별 12장", "",
             "모델 | 가중치 | 출력 | 입력 12장 추론 시간", "--- | --- | --- | ---"]
    for name, result in results.items():
        lines.append(f"{name} | {result['weight_status']} | {result['embedding_shape']} | {result['inference_seconds_for_all_images']:.3f}초")
    lines.extend(["", "두 모델 모두 유한값, L2 정규화, 반복 재현성, 단일/배치 일치, 입력 변화 반영 확인.",
                  "CompNet은 Tongji 사전학습 가중치 사용. LaKNet은 체크포인트 미지정 시 무학습 구조 확인만 수행.",
                  "LaKNet 무학습 출력은 매우 작아 L2 norm만 float64로 계산하며, backbone은 float32 원본 구조 유지.",
                  "인식 성능, BCH 복구율, 두 모달리티 상호 보완성에 대한 결론을 내리는 실험은 아님."])
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(f"PASS: both extractors. Summary: {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
