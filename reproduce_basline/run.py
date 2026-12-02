"""Literature-based representation baselines with the existing BCH (512 bits,t=32).

Run as `bash feature_extractors/run.sh -u -m reproduce_basline.run`.
--check-only is read-only; --smoke trains briefly but is not a performance run.
"""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
# Process-local setting required for deterministic CUDA matrix multiplication.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from scripts.common.data import Embeddings
from scripts.common.paths import ROOT
from scripts.common.runtime import duration, sha256, write_csv, write_json
from .bch import BCHSketch
from .evaluation import distance_metrics, evaluate, infer, selection
from .models import FITTED, FIXED, METHODS, NEURAL, LinearHash, NeuralHash, fit_pca, mdh_loss
from .protocol import bank, identity_batches, make_plan, participants


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--embedding-dir", type=Path, default=ROOT/"feature_extractors/results/full_dataset_check")
    p.add_argument("--output-dir", type=Path, default=ROOT/"reproduce_basline/results")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    p.add_argument("--bch-t", type=int, choices=(32,), default=32)
    p.add_argument("--enroll-count", type=int, choices=(5,), default=5)
    p.add_argument("--split-seed", type=int, default=17)
    p.add_argument("--sample-seed", type=int, default=2026)
    p.add_argument("--projection-seed", type=int, default=614)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--train-rounds", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--gmu-width", type=int, default=64)
    p.add_argument("--input-scale", type=float, default=math.sqrt(512))
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--quantization-weight", type=float, default=.01)
    p.add_argument("--balance-weight", type=float, default=.01)
    p.add_argument("--betas", type=float, nargs="+", default=[1., 2., 5., 10.])
    p.add_argument("--itq-iterations", type=int, default=50)
    p.add_argument("--fit-rounds", type=int, default=4)
    p.add_argument("--max-far", type=float, default=.001)
    p.add_argument("--min-impostor-mean", type=float, default=96.)
    p.add_argument("--min-variable-bits", type=int, default=256)
    p.add_argument("--max-constant-probe", type=float, default=.01)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p


def validate(args):
    for key in ("epochs", "train_rounds", "hidden", "gmu_width", "itq_iterations", "fit_rounds", "threads", "log_every"):
        if getattr(args, key) < 1:
            raise ValueError(key + " must be positive")
    if args.batch_size < 2 or args.bch_t != 32 or args.enroll_count != 5:
        raise ValueError("Need batch>=2, enrollment=5, BCH t=32")
    for key in ("input_scale", "lr", "weight_decay", "quantization_weight", "balance_weight"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0 or (key in ("input_scale", "lr") and value == 0):
            raise ValueError("Invalid " + key)
    if args.betas != sorted(args.betas) or not all(math.isfinite(b) and b > 0 for b in args.betas):
        raise ValueError("betas must be finite, positive and nondecreasing")
    if len(set(args.methods)) != len(args.methods) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate method or seed")
    if min(args.seeds + [args.split_seed, args.sample_seed, args.projection_seed]) < 0:
        raise ValueError("Negative random seed")
    if not 0 <= args.max_far <= 1 or not 0 <= args.max_constant_probe <= 1:
        raise ValueError("Rates must be in [0,1]")
    if not 0 <= args.min_variable_bits <= 512 or not 0 <= args.min_impostor_mean <= 512:
        raise ValueError("Invalid guard bit counts")
    if not args.check_only and args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu or check GPU availability in your terminal. No environment changes made.")


class Reporter:
    def __init__(self, output, smoke):
        self.output, self.smoke = output, smoke
        self.started, self.last = time.perf_counter(), 0.

    def update(self, event, force=False):
        now = time.perf_counter()
        if not force and now - self.last < 5:
            return
        self.last = now
        value = dict(state="running", smoke=self.smoke, elapsed_seconds=now-self.started, **event)
        write_json(self.output/"status.json", value)
        message = (f"{event.get('detail', '')} | {event.get('stage', '')} "
                   f"{event.get('done', 0)}/{event.get('total', 0)} | elapsed {duration(now-self.started)} "
                   f"| stage ETA {duration(event.get('eta_seconds'))}")
        if event.get("training_eta_seconds") is not None:
            message += " | neural training remaining~ " + duration(event["training_eta_seconds"]) + " (ITQ/BCH extra)"
        if event.get("validation"):
            m = event["validation"]
            message += f" | val HD={m['genuine_macro_hamming']:.2f}, <=32={m['genuine_macro_within_t']:.2%}, EER={m['eer_discrete']:.2%}"
        print(message, flush=True)
        with (self.output/"progress.log").open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")


def snapshot(output):
    files = [p for p in Path(__file__).parent.iterdir() if p.suffix in (".py", ".cpp", ".md", ".json", ".sh")]
    files += [ROOT/"scripts/common"/name for name in ("__init__.py", "data.py", "runtime.py", "paths.py")]
    files += [ROOT/"scripts/__init__.py", ROOT/"feature_extractors/run.sh"]
    files += [ROOT/"BCH"/name for name in ("BCH.cpp", "BCH.hpp")]
    hashes = {}
    for source in files:
        dest = output/"source"/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        hashes[str(source)] = sha256(source)
    return hashes


def save(path, model, metadata):
    torch.save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()}, metadata=metadata), path)


def restore(path, model):
    value = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(value["model"])
    return value["metadata"]


def build_model(method, classes, seed, args):
    if method in NEURAL:
        return NeuralHash(method, classes, args.hidden, args.gmu_width, args.input_scale)
    return LinearHash(method, args.projection_seed if seed < 0 else seed)


def validation_metrics(model, x, plan):
    return distance_metrics(infer(model, x["ef"], x["ep"]), infer(model, x["qf"], x["qp"]), plan, 32)


def choice_keys(metrics, args):
    recovery_key, reasons = selection(metrics, args)
    eer_key = (int(not reasons), -metrics["eer_discrete"], -metrics["genuine_macro_hamming"])
    return dict(best_eer=eer_key, best_recovery=recovery_key), reasons


def fit_neural(model, data, users, val_plan, val_bank, args, directory, seed, reporter, future_epochs):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    started, history, best = time.perf_counter(), [], {}
    for epoch in range(args.epochs + 1):
        totals, steps = {}, 0
        if epoch:
            beta_index = min(len(args.betas)-1, (epoch-1)*len(args.betas)//args.epochs)
            model.beta.fill_(args.betas[beta_index])
            plan = make_plan(data, users, "train", 5, args.sample_seed, epoch)
            x = bank(data, plan, args.device)
            rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 47]))
            batches = list(identity_batches(plan, args.batch_size, args.train_rounds, rng))
            model.train()
            for step, (uid, qid) in enumerate(batches, 1):
                uid, qid = torch.as_tensor(uid, device=args.device), torch.as_tensor(qid, device=args.device)
                raw = model(torch.cat((x["ef"][uid], x["qf"][qid])),
                            torch.cat((x["ep"][uid], x["qp"][qid])))
                loss, parts = mdh_loss(model, raw, torch.cat((uid, uid)), args.quantization_weight, args.balance_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite MDH objective")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                for key, value in dict(loss=loss, **parts).items():
                    totals[key] = totals.get(key, 0.) + float(value.detach())
                steps += 1
                done = epoch - 1 + step / len(batches)
                rate = (time.perf_counter()-started) / done
                reporter.update(dict(stage="training", detail=f"{model.method} seed={seed}",
                                     done=round(done, 2), total=args.epochs, eta_seconds=rate*(args.epochs-done),
                                     training_eta_seconds=rate*(args.epochs-done+future_epochs)))
        metrics = validation_metrics(model, val_bank, val_plan)
        keys, reasons = choice_keys(metrics, args)
        meta = dict(method=model.method, seed=seed, epoch=epoch, beta=float(model.beta),
                    guard_passed=not reasons, guard_failures=reasons, validation=metrics)
        if epoch == 0:
            save(directory/"initial.pt", model, meta)
        else:
            # Epoch zero is retained as a diagnostic, never mislabeled as trained.
            for endpoint, key in keys.items():
                if endpoint not in best or key > best[endpoint]:
                    best[endpoint] = key
                    selected = dict(meta, endpoint=endpoint, selection_key=list(key))
                    save(directory/(endpoint+".pt"), model, selected)
                    write_json(directory/(endpoint+".json"), selected)
        row = dict(epoch=epoch, beta=float(model.beta),
                   **{key: totals[key]/steps if steps else None for key in ("loss", "ce", "quantization", "balance")},
                   val_genuine_HD=metrics["genuine_macro_hamming"], val_within32=metrics["genuine_macro_within_t"],
                   val_impostor_within32=metrics["impostor"]["within_t"], val_EER=metrics["eer_discrete"],
                   guard_passed=not reasons, variable_bits=metrics["variable_bits"])
        history.append(row)
        write_csv(directory/"history.csv", list(history[0]), history)
        if epoch % args.log_every == 0 or epoch == args.epochs:
            rate = (time.perf_counter()-started)/epoch if epoch else None
            reporter.update(dict(stage="training", detail=f"{model.method} seed={seed}", done=epoch,
                                 total=args.epochs, eta_seconds=rate*(args.epochs-epoch) if rate else None,
                                 training_eta_seconds=rate*(args.epochs-epoch+future_epochs) if rate else None,
                                 validation=metrics), True)
    save(directory/"last.pt", model, meta)
    return [(model.method, endpoint, seed, directory/(endpoint+".pt")) for endpoint in ("best_eer", "best_recovery")]


def calibration_pool(data, users, args):
    plan = make_plan(data, users, "train", 5, args.sample_seed, 1)
    x = bank(data, plan, "cpu")
    rng = np.random.default_rng(np.random.SeedSequence([args.sample_seed, 47]))
    ef, ep, qf, qp, selected_users, selected_queries = [], [], [], [], [], []
    for uid, qid in identity_batches(plan, args.batch_size, args.fit_rounds, rng):
        ef.append(x["ef"][uid]); ep.append(x["ep"][uid]); qf.append(x["qf"][qid]); qp.append(x["qp"][qid])
        selected_users.extend(uid.tolist())
        selected_queries.extend(qid.tolist())
    face, finger = torch.cat(ef+qf), torch.cat(ep+qp)
    return torch.cat((face, finger), -1), dict(plan=plan, samples=len(face),
        selected_users=selected_users, selected_query_rows=selected_queries,
        rows_per_identity=2*args.fit_rounds, note="TRAIN only, equal enrollment/query mass and equal virtual-user mass")


def record_row(method, endpoint, seed, split, result, selected):
    d, b = result["distance"], result["bch"]
    row = dict(method=method, endpoint=endpoint, seed=seed, split=split,
               selected_epoch=selected.get("epoch"), guard_passed=selected["guard_passed"],
               genuine_count=d["genuine"]["count"], genuine_HD=d["genuine"]["mean"],
               genuine_HD_std=d["genuine"]["std"], genuine_p95=d["genuine"]["p95"],
               genuine_within32=d["genuine_macro_within_t"], genuine_exact_BCH=b["genuine"]["exact_recovery"],
               genuine_wrong_candidate=b["genuine"]["wrong_candidate"],
               impostor_count=d["impostor"]["count"], impostor_HD=d["impostor"]["mean"],
               impostor_within32=d["impostor"]["within_t"], impostor_exact_BCH=b["impostor"]["exact_recovery"],
               EER=d["eer_discrete"], variable_bits=d["variable_bits"], unique_enrolled_fraction=d["unique_enrolled_fraction"],
               constant_probe_exact_BCH=b["constant_probe_exact_recovery"])
    for key in ("both_identities_different", "same_finger_different_face", "different_fingerprint_people"):
        row[key+"_count"] = b[key]["count"]
        row[key+"_exact_BCH"] = b[key]["exact_recovery"]
    for key, value in result["modality_probes"].items():
        row[key+"_exact_BCH"] = value["exact_recovery"]
    return row


def aggregate(rows):
    keys = ("method", "endpoint", "split")
    output = []
    for group in sorted({tuple(r[k] for k in keys) for r in rows}):
        members = [r for r in rows if tuple(r[k] for k in keys) == group]
        row = dict(zip(keys, group), runs=len(members))
        for metric in rows[0]:
            if metric in (*keys, "seed"):
                continue
            values = [float(r[metric]) for r in members if r[metric] is not None]
            row[metric+"_mean"] = float(np.mean(values)) if values else None
            row[metric+"_std"] = float(np.std(values)) if values else None
        output.append(row)
    return output


def write_summary(output, rows, smoke):
    lines = ["# BCH t=32 baseline comparison", "", "SMOKE ONLY — not research results." if smoke else
             "Exploratory results; same historical project split. All seeds are included (population SD).", "",
             "Primary endpoint: validation-selected best_eer. best_recovery is a separately selected secondary endpoint.", "",
             "| Method | Endpoint | Runs | Genuine HD | Within 32 | Exact BCH | Impostor BCH | Guard pass fraction |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["split"] != "test":
            continue
        def number(metric, percent=False):
            scale = 100 if percent else 1
            return f"{scale*row[metric+'_mean']:.2f} ± {scale*row[metric+'_std']:.2f}" + ("%" if percent else "")
        lines.append(f"| {row['method']} | {row['endpoint']} | {row['runs']} | {number('genuine_HD')} | "
                     f"{number('genuine_within32', True)} | {number('genuine_exact_BCH', True)} | "
                     f"{number('impostor_exact_BCH', True)} | {row['guard_passed_mean']:.2f} |")
    lines += ["", "Guard failures are retained as diagnostics, not valid high-performance systems.",
              "MUCT/UareU pairs are virtual; UareU contains only seven real participants. TEST has one fingerprint participant,",
              "so different-fingerprint-person FAR is unavailable, not zero. No cryptographic security level is established.",
              "512-bit representation recovery is measured; a complete FE/extracted key is not implemented.",
              "See config.json, SOURCES.json snapshot, protocols and metrics.json for adaptations and detailed diagnostics."]
    (output/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(data, groups, splits, plans, args):
    name = ("SMOKE_" if args.smoke else "baseline_") + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_dir/name
    output.mkdir(parents=True, exist_ok=False)
    reporter = Reporter(output, args.smoke)
    try:
        sources = snapshot(output)
        write_json(output/"config.json", dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            source_sha256=sources, input_sha256=data.hashes, python=platform.python_version(), torch=str(torch.__version__),
            device=args.device, exact_paper_replication=False, full_FE=False, virtual_pairing=True,
            helper_storage_bits=640, user_tau_stored=False, bch_t=32, representation_bits=512,
            test_use="Exploratory reuse of historical test people; not a new confirmatory test"))
        write_json(output/"splits.json", splits)
        write_json(output/"participants.json", groups)
        for split, plan in plans.items():
            write_json(output/(split+"_protocol.json"), plan)
        reporter.update(dict(stage="setup", detail=name, done=0, total=1), True)
        bch = BCHSketch(output/"bch", 32)
        val_bank = bank(data, plans["validation"], args.device)
        trials = [(seed, method) for seed in args.seeds for method in args.methods if method in NEURAL]
        endpoints = []
        for index, (seed, method) in enumerate(trials):
            torch.manual_seed(seed)
            model = build_model(method, len(groups["train"]), seed, args).to(args.device)
            directory = output/f"{method}_seed{seed}"
            directory.mkdir()
            write_json(directory/"parameters.json", dict(total=sum(p.numel() for p in model.parameters()),
                note="Paper-family widths retained; parameter counts are reported, not equalized."))
            endpoints += fit_neural(model, data, groups["train"], plans["validation"], val_bank, args,
                                    directory, seed, reporter, (len(trials)-index-1)*args.epochs)
            del model
        if any(method in FITTED for method in args.methods):
            x, pool_meta = calibration_pool(data, groups["train"], args)
            write_json(output/"pca_training_pool.json", pool_meta)
            reporter.update(dict(stage="PCA", detail="TRAIN only", done=0, total=1), True)
            mean, projection, retained = fit_pca(x)
            write_json(output/"pca_fit.json", dict(samples=len(x), retained_variance=retained, fit_split="train"))
            for method in args.methods:
                if method not in FITTED:
                    continue
                for seed in (args.seeds if method == "itq" else [-1]):
                    model = LinearHash(method, max(seed, 0))
                    model.set_pca(mean, projection)
                    directory = output/f"{method}_seed{seed}"
                    directory.mkdir()
                    if method == "itq":
                        start = time.perf_counter()
                        def progress(step, total, error):
                            reporter.update(dict(stage="ITQ", detail=f"seed={seed} quantization={error:.6f}", done=step, total=total,
                                eta_seconds=(time.perf_counter()-start)/step*(total-step) if step else None), step == total)
                        history = model.fit_itq(x, args.itq_iterations, seed, progress)
                        write_csv(directory/"history.csv", list(history[0]), history)
                    metrics = validation_metrics(model.to(args.device), val_bank, plans["validation"])
                    _, reasons = choice_keys(metrics, args)
                    meta = dict(method=method, seed=seed, epoch=None, guard_passed=not reasons,
                                guard_failures=reasons, validation=metrics, fit_split="train")
                    save(directory/"fitted.pt", model, meta)
                    endpoints.append((method, "fitted", seed, directory/"fitted.pt"))
                    del model
        endpoints += [(method, "fixed", -1, None) for method in args.methods if method in FIXED]
        # Freeze every model choice before any TEST forward or BCH evaluation.
        selected_hashes = {str(p): sha256(p) for _, _, _, p in endpoints if p is not None}
        write_json(output/"selection_complete.json", selected_hashes)
        test_bank = bank(data, plans["test"], args.device)
        rows, start = [], time.perf_counter()
        for index, (method, endpoint, seed, checkpoint) in enumerate(endpoints):
            model = build_model(method, len(groups["train"]), seed, args).to(args.device)
            if checkpoint is not None:
                selected = restore(checkpoint, model)
            else:
                metrics = validation_metrics(model, val_bank, plans["validation"])
                _, reasons = choice_keys(metrics, args)
                selected = dict(epoch=None, guard_passed=not reasons, guard_failures=reasons)
            for split, x in (("validation", val_bank), ("test", test_bank)):
                label = f"{index+1}/{len(endpoints)} {method}/{endpoint}/seed{seed}/{split}"
                result = evaluate(model, x, plans[split], bch,
                                  output/"evaluation"/f"{method}_seed{seed}"/endpoint/split, label, reporter.update)
                rows.append(record_row(method, endpoint, seed, split, result, selected))
                write_csv(output/"comparison.csv", list(rows[0]), rows)
            done = index + 1
            reporter.update(dict(stage="final_evaluation", detail=method+"/"+endpoint, done=done, total=len(endpoints),
                                 eta_seconds=(time.perf_counter()-start)/done*(len(endpoints)-done)), True)
        summary = aggregate(rows)
        write_csv(output/"aggregate.csv", list(summary[0]), summary)
        write_summary(output, summary, args.smoke)
        data.assert_unchanged()
        for path, digest in {**sources, **selected_hashes}.items():
            if sha256(path) != digest:
                raise RuntimeError("Source/checkpoint changed during execution: " + path)
        write_json(output/"status.json", dict(state="completed", smoke=args.smoke, neural_trials=len(trials),
            evaluated_endpoints=len(endpoints), elapsed_seconds=time.perf_counter()-reporter.started))
        print(f"Completed: {output}/summary.md", flush=True)
        return output
    except BaseException as error:
        write_json(output/"status.json", dict(state="failed", smoke=args.smoke, error=repr(error),
            elapsed_seconds=time.perf_counter()-reporter.started))
        raise


def main(argv=None):
    args = parser().parse_args(argv)
    if args.smoke:
        args.seeds = [17]
        args.epochs = args.train_rounds = 1
        args.itq_iterations = 2
        # Keep real 512-bit architecture and full person split in smoke tests.
    validate(args)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = Embeddings(args.embedding_dir)
    groups, splits = participants(data, args.split_seed)
    plans = {split: make_plan(data, groups[split], split, 5, args.sample_seed) for split in ("validation", "test")}
    for split, users in groups.items():
        print(f"{split}: {len(users)} virtual users; {len({u['fingerprint_person'] for u in users})} real fingerprint participants", flush=True)
    print(f"Device={args.device}; 512 bits; BCH t=32; enrollment 5 mean/query 1; no radius-training loss", flush=True)
    if args.check_only:
        make_plan(data, groups["train"], "train", 5, args.sample_seed, 1)
        if any(method in FITTED for method in args.methods) and 2*args.fit_rounds*len(groups["train"]) <= 512:
            raise ValueError("Need a larger --fit-rounds for 512-D PCA")
        data.assert_unchanged()
        print("Read-only check passed. No outputs, training or compilation.")
        return
    if any(method in FITTED for method in args.methods) and 2*args.fit_rounds*len(groups["train"]) <= 512:
        raise ValueError("Need a larger --fit-rounds for 512-D PCA")
    run(data, groups, splits, plans, args)


if __name__ == "__main__":
    main()
