"""Train LaKNet on TRAIN people; freeze, then test both extractors at tau=0."""
import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

from feature_extractors.compnet import CompNetExtractor
from feature_extractors.laknet import LaKNetExtractor
from feature_extractors.palm_smoke_test import check_vendor
from reproduce_basline.bch import BCHSketch
from scripts.common.runtime import Log, duration, sha256, write_json
from .data import load_archive, split_people, enrollment_plan
from .metrics import distance_metrics, evaluate_bch

ROOT = Path(__file__).resolve().parents[2]


class PalmTrainingSet(Dataset):
    def __init__(self, images, rows, people):
        self.images = images
        self.indices = [r["index"] for r in rows if r["person"] in people]
        keys = sorted({rows[i]["identity"] for i in self.indices})
        self.classes = keys
        self.labels = [keys.index(rows[i]["identity"]) for i in self.indices]
        # Conservative ROI augmentation for this small dataset; no hand mirroring.
        self.transform = T.Compose([
            T.RandomResizedCrop(224, scale=(.8, 1.), ratio=(.9, 1.1), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(), T.Normalize([.288]*3, [.264]*3),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        return self.transform(self.images[self.indices[item]]), self.labels[item]


def inference_transform():
    return T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                      T.ToTensor(), T.Normalize([.288]*3, [.264]*3)])


@torch.inference_mode()
def infer_backbone(backbone, images, indices, device, batch_size):
    backbone.eval()
    transform = inference_transform()
    features = np.zeros((len(images), 512), np.float32)
    for offset in range(0, len(indices), batch_size):
        ids = indices[offset:offset+batch_size]
        x = torch.stack([transform(images[i]) for i in ids]).to(device)
        raw = backbone(x)[-1].mean((2, 3))
        norm = torch.linalg.vector_norm(raw.double(), dim=1, keepdim=True)
        if not torch.isfinite(raw).all() or not torch.isfinite(norm).all() or (norm <= 0).any():
            raise RuntimeError("Invalid LaKNet validation embedding")
        features[ids] = (raw.double()/norm).float().cpu().numpy()
    return features


def save_torch(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("/home/uxm2/Downloads/multimodal pp and pv.zip"))
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--lr", type=float, default=.01)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=6, help="Validation checks without an improvement")
    p.add_argument("--min-epochs", type=int, default=30)
    p.add_argument("--smoke", action="store_true", help="Two training batches plus val/BCH on a small subset; no scientific result")
    args = p.parse_args()
    if args.resume:
        config = json.loads((args.resume / "config.json").read_text())
        config["resume"] = str(args.resume)
        if args.device != "auto":
            config["device"] = args.device
        args = argparse.Namespace(**config)
        args.output, args.resume, args.archive = Path(args.output), Path(args.resume), Path(args.archive)
    if min(args.epochs, args.batch_size, args.threads, args.eval_every, args.patience) < 1:
        p.error("Positive epoch, batch, thread, validation and patience settings are required")
    return args


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; check execution permissions/runtime")
    if args.output is None:
        args.output = ROOT / "feature_extractors/results" / (("SMOKE_" if args.smoke else "") + "palm_tau0_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out = args.output
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    elif (out / "final_results.json").exists():
        raise RuntimeError("This experiment is already complete; refusing to overwrite its results")
    log = Log(out)
    started = time.perf_counter()
    log.message(f"Output: {out}\nDevice: {device}; GPU: {torch.cuda.get_device_name(0) if device=='cuda' else 'none'}")
    def status(stage, **kwargs):
        write_json(out / "status.json", dict(stage=stage, elapsed_seconds=time.perf_counter()-started, **kwargs))
    status("audit_dataset")
    source_info = {name: check_vendor(name) for name in ("compnet", "laknet")}
    rows, images, audit = load_archive(args.archive)
    split = split_people(rows, args.seed)
    if args.smoke:
        split = {k: v[:2] for k, v in split.items()}
    plans = {name: enrollment_plan(rows, split[name], seed=101) for name in ("val", "test")}
    write_json(out / "dataset_audit.json", audit)
    write_json(out / "manifest.json", rows)
    write_json(out / "split.json", split)
    write_json(out / "plans.json", plans)
    data_hash = sha256(args.archive)
    provenance = dict(archive_sha256=data_hash, extractors=source_info, torch=str(torch.__version__),
                      original_laknet_backbone_unmodified=True, full_original_training_reproduction=False,
                      training_adaptations="98-person data; 100-epoch cap; conservative ROI crop; person-disjoint cosine-EER selection; no StarMix",
                      source_hashes={})
    snapshot_paths = list(Path(__file__).parent.glob("*.py")) + [ROOT / "feature_extractors/laknet/extractor.py", ROOT / "feature_extractors/compnet/extractor.py",
                      ROOT / "feature_extractors/laknet/vendor/backbones/starlknet.py", ROOT / "feature_extractors/laknet/vendor/backbones/base_backbone.py",
                      ROOT / "reproduce_basline/bch.py", ROOT / "reproduce_basline/bch_bridge.cpp", ROOT / "BCH/BCH.cpp", ROOT / "BCH/BCH.hpp"]
    for source in snapshot_paths:
        rel = source.relative_to(ROOT)
        provenance["source_hashes"][str(rel)] = sha256(source)
        target = out / "source" / rel
        if not args.resume:
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    if args.resume:
        previous = json.loads((out / "provenance.json").read_text())
        if data_hash != previous["archive_sha256"] or provenance["source_hashes"] != previous["source_hashes"]:
            raise RuntimeError("Data or training source changed since original run; resume rejected")
    else:
        write_json(out / "provenance.json", provenance)
    log.message(f"Dataset: {audit['people']} people, {audit['hands']} hands, {len(rows)} pairs after deduplication")
    log.message(f"People split: TRAIN={len(split['train'])}, VAL={len(split['val'])}, TEST={len(split['test'])}; both hands stay together")
    train_set = PalmTrainingSet(images["palmvein"], rows, split["train"])
    val_indices = [r["index"] for r in rows if r["person"] in split["val"]]
    # Use official initialization through the already checked wrapper, then enable training.
    holder = LaKNetExtractor(allow_random=True, seed=args.seed)
    backbone = holder.model.to(device); backbone.requires_grad_(True)
    head = nn.Linear(512, len(train_set.classes)).to(device)
    parameters = list(backbone.parameters()) + list(head.parameters())
    optimizer = torch.optim.SGD(parameters, lr=args.lr, momentum=.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False,
                        pin_memory=device == "cuda")
    best_key, best_epoch, stale, start_epoch = None, None, 0, 1
    history = []
    if args.resume:
        state = torch.load(out / "training_last.pt", map_location=device, weights_only=True)
        backbone.load_state_dict(state["backbone"], strict=True); head.load_state_dict(state["head"], strict=True)
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        best_key, best_epoch, stale = tuple(state["best_key"]), state["best_epoch"], state["stale"]
        start_epoch = state["epoch"] + 1
        history = json.loads((out / "training_history.json").read_text())
        history = [h for h in history if h["epoch"] < start_epoch]
    else:
        initial = infer_backbone(backbone, images["palmvein"], val_indices, device, args.batch_size)
        initial_metrics = distance_metrics(initial, plans["val"])[0]
        write_json(out / "epoch0_validation_diagnostic.json", initial_metrics)
        log.message(f"Epoch 0 diagnostic only, not eligible for checkpoint: cosine EER={initial_metrics['cosine_eer']['eer']:.4f}")
    log.message(f"LaKNet-small: {len(train_set)} training images, {len(train_set.classes)} palm classes; SGD lr={args.lr}, CE loss")
    training_started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs+1):
        torch.manual_seed(args.seed + epoch); random.seed(args.seed + epoch); np.random.seed(args.seed + epoch)
        backbone.train(); head.train()
        total_loss, correct, samples = 0., 0, 0
        epoch_start = time.perf_counter()
        step_count = min(len(loader), 2) if args.smoke else len(loader)
        for step, (x, y) in enumerate(loader, 1):
            if step > step_count:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pooled = backbone(x)[-1].mean((2, 3))
            logits = head(pooled)
            loss = nn.functional.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch}, step {step}")
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(parameters, 5.)
            if not torch.isfinite(grad_norm):
                raise RuntimeError("Nonfinite gradient")
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            correct += int((logits.argmax(1) == y).sum().item()); samples += len(y)
            if step == 1 or step % 20 == 0 or step == step_count:
                done_epochs = epoch - start_epoch + step / step_count
                eta = (time.perf_counter()-training_started)/done_epochs*(args.epochs-epoch+1-step/step_count)
                log.message(f"epoch {epoch}/{args.epochs} step {step}/{step_count} loss={total_loss/samples:.4f} train_acc={correct/samples:.3f} ETA<={duration(eta)}")
                status("training", epoch=epoch, epochs=args.epochs, step=step, steps=step_count, eta_seconds=eta,
                       best_epoch=best_epoch, train_loss=total_loss/samples)
        scheduler.step()
        record = dict(epoch=epoch, train_loss=total_loss/samples, train_accuracy=correct/samples,
                      lr=optimizer.param_groups[0]["lr"], train_seconds=time.perf_counter()-epoch_start)
        if epoch % args.eval_every == 0 or epoch == args.epochs or args.smoke:
            status("validation", epoch=epoch)
            features = infer_backbone(backbone, images["palmvein"], val_indices, device, args.batch_size)
            val = distance_metrics(features, plans["val"])[0]
            gap = val["genuine_same_hand"]["cosine_mean"] - val["impostor_different_person"]["cosine_mean"]
            key = (-val["cosine_eer"]["eer"], gap)
            improved = best_key is None or key > best_key
            if improved:
                best_key, best_epoch, stale = key, epoch, 0
                save_torch(out / "best_backbone.pt", {"state_dict": {k: v.detach().cpu() for k, v in backbone.state_dict().items()},
                           "epoch": epoch, "training_people": split["train"], "training_classes": train_set.classes,
                           "selection": "minimum VAL cosine EER; cosine separation tie-break; epoch0 excluded",
                           "arch": "small", "trained": True, "seed": args.seed, "validation": val, "smoke_only": args.smoke})
                write_json(out / "best_validation.json", dict(epoch=epoch, metrics=val))
            else:
                stale += 1
            record["validation"] = val
            log.message(f"VAL epoch {epoch}: cosine EER={val['cosine_eer']['eer']:.4f}, genuine HD={val['genuine_same_hand']['hamming']['mean']:.2f}, <=32={val['genuine_same_hand']['hamming']['within_t']:.3f}, FAR32={val['impostor_different_person']['hamming']['within_t']:.4f}; best={best_epoch}")
            save_torch(out / "training_last.pt", dict(epoch=epoch, backbone=backbone.state_dict(), head=head.state_dict(),
                       optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), best_key=best_key,
                       best_epoch=best_epoch, stale=stale))
        history.append(record); write_json(out / "training_history.json", history)
        if args.smoke or (epoch >= args.min_epochs and stale >= args.patience):
            log.message(f"Training stopped after epoch {epoch}; best trained checkpoint epoch={best_epoch}")
            break
    if best_epoch is None:
        raise RuntimeError("No trained checkpoint selected")
    # The test set is accessed for model evaluation only after this decision.
    write_json(out / "selection_locked.json", dict(best_epoch=best_epoch, checkpoint_sha256=sha256(out / "best_backbone.pt"),
               selection="VAL continuous cosine EER, tie-break cosine gap", test_used_for_selection=False,
               threshold=0, bch_t=32, training_people=split["train"]))
    del backbone, head, optimizer, parameters, holder
    if device == "cuda":
        torch.cuda.empty_cache()
    embeddings = {}
    for name, modality, extractor in (("compnet", "palmprint", CompNetExtractor(device=device)),
                                      ("laknet", "palmvein", LaKNetExtractor(out / "best_backbone.pt", device=device))):
        status("embedding_extraction", modality=modality)
        features = np.zeros((len(rows), 512), np.float32)
        chosen = list(range(len(rows))) if not args.smoke else sorted({i for p in plans.values() for i in p["query"]} | {i for p in plans.values() for row in p["enrollment"] for i in row})
        for offset in range(0, len(chosen), args.batch_size):
            indices = chosen[offset:offset+args.batch_size]
            features[indices] = extractor.extract_batch([images[modality][i] for i in indices])
            if offset % (args.batch_size*10) == 0 or offset + args.batch_size >= len(chosen):
                log.message(f"{name} embeddings {min(offset+args.batch_size,len(chosen))}/{len(chosen)}")
        np.savez_compressed(out / f"{name}_embeddings.npz", embeddings=features, indices=np.arange(len(rows)),
                            person=np.asarray([r["person"] for r in rows]), hand=np.asarray([r["hand"] for r in rows]),
                            extraction_indices=np.asarray(chosen))
        embeddings[modality] = features
    bch = BCHSketch(out / "bch_build", t=32)
    final = dict(best_laknet_epoch=best_epoch, completed_training_epochs=history[-1]["epoch"],
                 smoke_only=args.smoke, split=split, n=512, threshold=0, t=32, modalities={},
                 interpretation="Independent modality baselines; no fusion. Exact registered-bit reconstruction, not full FE/key-security evaluation.")
    for modality, features in embeddings.items():
        status("test_evaluation", modality=modality)
        final["modalities"][modality] = evaluate_bch(features, plans["test"], bch, out / "test" / modality, log.message)
    write_json(out / "final_results.json", final)
    table = ["# CompNet / LaKNet, τ=0 기준선", "", f"LaKNet 선택 epoch: {best_epoch}; 학습 종료 epoch: {history[-1]['epoch']}",
             "등록 5장 단위 임베딩의 평균 → τ=0 이진화; 질의 1장 → τ=0 이진화; 512비트, BCH t=32.",
             "시험 사람은 추출기 학습/체크포인트 선택에서 제외. CompNet 외부 사전학습 데이터와의 동일인 중복은 독립적으로 확인되지 않음.", "",
             "| 모달리티 | 동일 손 코사인 | 타인 코사인 | 동일 손 평균 오류 | 타인 평균 거리 | 동일 손 ≤32 | 타인 ≤32 | BCH 등록 비트 정확 복구 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in final["modalities"].items():
        g, n = result["distance"]["genuine_same_hand"], result["distance"]["impostor_different_person"]
        table.append(f"| {name} | {g['cosine_mean']:.4f} | {n['cosine_mean']:.4f} | {g['hamming']['mean']:.2f} | {n['hamming']['mean']:.2f} | {100*g['hamming']['within_t']:.2f}% | {100*n['hamming']['within_t']:.2f}% | {100*result['bch']['genuine_same_hand']['exact_registered_bits_recovered']:.2f}% |")
    table.extend(["", "같은 사람의 반대 손은 타인과 별도로 metrics.json에 집계.",
                  "낮은 평균 오류만으로 성공을 판단하지 않고, 타인 수락·고정 비트·상수 입력 복구 결과를 함께 확인해야 함.",
                  "원 논문 전체 학습 재현이 아닌, 고정된 공식 backbone을 현재 데이터에 학습한 기준선."])
    if args.smoke:
        table.insert(1, "\n**SMOKE TEST ONLY — 성능 결과로 사용 금지.**")
    (out / "REPORT.md").write_text("\n".join(table)+"\n")
    status("completed", best_epoch=best_epoch, final_results=str(out / "final_results.json"))
    log.message(f"COMPLETE: {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
