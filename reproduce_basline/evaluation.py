"""Distance screening and exact BCH reconstruction, including false candidates."""
from pathlib import Path
import time

import numpy as np
import torch

from scripts.common.runtime import write_json, duration


@torch.no_grad()
def infer(model, face, finger, batch_size=128):
    model.eval()
    return np.concatenate([(model(face[i:i+batch_size], finger[i:i+batch_size]) >= 0).to(torch.uint8).cpu().numpy()
                           for i in range(0, len(face), batch_size)])


def matrices(enrolled, query, plan):
    e, q = enrolled.astype(np.int32), query.astype(np.int32)
    d = e.sum(1)[:, None] + q.sum(1)[None] - 2 * (e @ q.T)
    labels = np.asarray(plan["labels"])
    users = plan["users"]
    keys = np.asarray([u["fingerprint_person"] + "/" + u["finger_id"] for u in users])
    people = np.asarray([u["fingerprint_person"] for u in users])
    same = np.arange(len(users))[:, None] == labels[None, :]
    same_finger = keys[:, None] == keys[labels][None, :]
    same_person = people[:, None] == people[labels][None, :]
    return d, dict(genuine=same, impostor=~same,
                   both_identities_different=~same & ~same_finger,
                   same_finger_different_face=~same & same_finger,
                   different_fingerprint_people=~same & ~same_person)


def summary(values, t):
    return dict(count=int(len(values)), mean=float(values.mean()) if len(values) else None,
                std=float(values.std()) if len(values) else None,
                median=float(np.median(values)) if len(values) else None,
                p90=float(np.quantile(values, .90)) if len(values) else None,
                p95=float(np.quantile(values, .95)) if len(values) else None,
                within_t=float((values <= t).mean()) if len(values) else None,
                exact_before_bch=float((values == 0).mean()) if len(values) else None)


def distance_metrics(enrolled, query, plan, t):
    d, masks = matrices(enrolled, query, plan)
    result = {key: summary(d[mask], t) for key, mask in masks.items()}
    # Each user has the same held-out query count; expose both micro and macro.
    labels = np.asarray(plan["labels"])
    own = d[labels, np.arange(len(labels))]
    result["genuine_macro_within_t"] = float(np.mean([(own[labels == i] <= t).mean() for i in range(len(enrolled))]))
    result["genuine_macro_hamming"] = float(np.mean([own[labels == i].mean() for i in range(len(enrolled))]))
    g, imp = d[masks["genuine"]], d[masks["impostor"]]
    thresholds = np.arange(-1, 513)
    fars = np.asarray([(imp <= x).mean() for x in thresholds])
    frrs = np.asarray([(g > x).mean() for x in thresholds])
    idx = np.argmin(abs(fars - frrs))
    result["eer_discrete"] = float((fars[idx] + frrs[idx]) / 2)
    all_bits = np.concatenate((enrolled, query))
    result["variable_bits"] = int(np.count_nonzero(all_bits.min(0) != all_bits.max(0)))
    result["ones_fraction"] = float(all_bits.mean())
    result["unique_enrolled_codes"] = len(np.unique(enrolled, axis=0))
    result["unique_enrolled_fraction"] = result["unique_enrolled_codes"] / len(enrolled)
    result["constant_probe_within_t"] = float((np.minimum(enrolled.sum(1), 512 - enrolled.sum(1)) <= t).mean())
    return result


def selection(metrics, args):
    reasons = []
    if metrics["impostor"]["within_t"] > args.max_far:
        reasons.append("impostor_distance_acceptance_above_limit")
    if metrics["impostor"]["mean"] < args.min_impostor_mean:
        reasons.append("impostor_distance_too_small")
    if metrics["variable_bits"] < args.min_variable_bits:
        reasons.append("too_many_constant_coordinates")
    if metrics["constant_probe_within_t"] > args.max_constant_probe:
        reasons.append("constant_probe_acceptance_above_limit")
    if reasons:
        key = (0, -metrics["impostor"]["within_t"], -metrics["eer_discrete"], -metrics["genuine_macro_hamming"])
    else:
        key = (1, metrics["genuine_macro_within_t"], -metrics["genuine_macro_hamming"], -metrics["eer_discrete"])
    return key, reasons


def reconstruction_metrics(enrolled, query, helpers, plan, bch, name, callback=None):
    _, masks = matrices(enrolled, query, plan)
    # Every enrollment against every query; do not infer BCH outcomes from distance.
    left, right = np.indices((len(enrolled), len(query)))
    left, right = left.ravel(), right.ravel()
    exact, wrong, found = np.zeros(len(left), bool), np.zeros(len(left), bool), np.zeros(len(left), bool)
    started = time.perf_counter()
    for start in range(0, len(left), 256):
        a, q = left[start:start+256], right[start:start+256]
        recovered, valid = bch.recover(query[q], helpers[a])
        matched = valid & (recovered == enrolled[a]).all(1)
        found[start:start+len(a)] = valid
        exact[start:start+len(a)] = matched
        wrong[start:start+len(a)] = valid & ~matched
        done = start + len(a)
        if callback:
            callback(dict(stage="bch_evaluation", detail=name, done=done, total=len(left),
                          eta_seconds=(time.perf_counter()-started)/done*(len(left)-done)))
    result = {}
    for group, mask in masks.items():
        mask = mask.ravel(); count = int(mask.sum())
        result[group] = dict(count=count,
                            exact_recovery=float(exact[mask].mean()) if count else None,
                            candidate_returned=float(found[mask].mean()) if count else None,
                            wrong_candidate=float(wrong[mask].mean()) if count else None,
                            no_candidate=float((~found[mask]).mean()) if count else None)
    # Known constant guesses only; this is not a public-helper security proof.
    guesses = np.concatenate((np.zeros_like(enrolled), np.ones_like(enrolled)))
    recovered, valid = bch.recover(guesses, np.tile(helpers, (2, 1)))
    success = (valid & (recovered == np.tile(enrolled, (2, 1))).all(1)).reshape(2, -1)
    result["constant_probe_exact_recovery"] = float(success.any(0).mean())
    return result


def evaluate(model, bank, plan, bch, directory, label, callback=None):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    enrolled = infer(model, bank["ef"], bank["ep"])
    query = infer(model, bank["qf"], bank["qp"])
    helper = bch.sketch(enrolled)
    result = dict(distance=distance_metrics(enrolled, query, plan, bch.t),
                  bch=reconstruction_metrics(enrolled, query, helper, plan, bch, label, callback),
                  format="BCH512-v1", n=512, t=bch.t, helper_storage_bits=20*bch.t,
                  additional_tau_bits=0, full_FE=False)
    # Keep one modality correct while replacing or zeroing the other.
    labels = np.asarray(plan["labels"])
    fingers = [(u["fingerprint_person"], u["finger_id"]) for u in plan["users"]]
    partner = [next(j for j, other in enumerate(labels) if fingers[other] != fingers[own]) for own in labels]
    probes = dict(replaced_face=(bank["qf"][partner], bank["qp"]),
                  replaced_finger=(bank["qf"], bank["qp"][partner]),
                  missing_face=(torch.zeros_like(bank["qf"]), bank["qp"]),
                  missing_finger=(bank["qf"], torch.zeros_like(bank["qp"])))
    result["modality_probes"] = {}
    for name, (face, finger) in probes.items():
        bits = infer(model, face, finger)
        recovered, valid = bch.recover(bits, helper[labels])
        exact = valid & (recovered == enrolled[labels]).all(1)
        result["modality_probes"][name] = dict(count=len(bits), exact_recovery=float(exact.mean()),
                                               mean_hamming=float((bits != enrolled[labels]).sum(1).mean()),
                                               candidate_returned=float(valid.mean()))
    # Persist only serialized helper, not the enrollment bits, in the public file.
    np.savez_compressed(directory/"public_sketch.npz", sketch=helper)
    np.savez_compressed(directory/"codes_private.npz", enrolled=enrolled, query=query,
                        query_user=np.asarray(plan["labels"]))
    distances, masks = matrices(enrolled, query, plan)
    # Empirical distributions, not just a mean that can hide failed pairs.
    np.savez_compressed(directory/"distance_histograms.npz", errors=np.arange(513),
                        **{key: np.bincount(distances[mask], minlength=513)
                           for key, mask in masks.items()})
    write_json(directory/"metrics.json", result)
    return result
