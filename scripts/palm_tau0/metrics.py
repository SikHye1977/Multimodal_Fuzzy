"""Independent modality metrics. Exact reconstruction is separate from HD <= 32."""
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_curve

from scripts.common.runtime import write_json
from reproduce_basline.evaluation import summary


def normalize(x):
    norm = np.linalg.norm(x.astype(np.float64), axis=-1, keepdims=True)
    if not np.isfinite(x).all() or (norm <= 0).any():
        raise ValueError("Invalid embeddings")
    return (x / norm).astype(np.float32)


def representations(embeddings, plan):
    enrolled = np.stack([embeddings[index].mean(0) for index in plan["enrollment"]])
    query = embeddings[plan["query"]]
    # Normalizing a nonzero mean does not change its zero-threshold signs.
    enrolled, query = normalize(enrolled), normalize(query)
    return enrolled, query, (enrolled >= 0).astype(np.uint8), (query >= 0).astype(np.uint8)


def masks(plan):
    labels = np.asarray(plan["labels"])
    same_hand = np.arange(len(plan["users"]))[:, None] == labels[None, :]
    people = np.asarray([u["person"] for u in plan["users"]])
    same_person = people[:, None] == people[labels][None, :]
    return {"genuine_same_hand": same_hand,
            "impostor_different_person": ~same_person,
            "same_person_other_hand": same_person & ~same_hand}


def eer(genuine, impostor):
    labels = np.r_[np.ones(len(genuine)), np.zeros(len(impostor))]
    fpr, tpr, thresholds = roc_curve(labels, np.r_[genuine, impostor])
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return {"eer": float((fpr[i] + fnr[i]) / 2), "far": float(fpr[i]), "frr": float(fnr[i]),
            "threshold": float(thresholds[i]) if np.isfinite(thresholds[i]) else None,
            "threshold_is_reject_all": bool(not np.isfinite(thresholds[i])),
            "method": "nearest empirical ROC point; average of FAR and FRR"}


def distance_metrics(embeddings, plan):
    enrolled, query, ebits, qbits = representations(embeddings, plan)
    sim = np.clip(enrolled @ query.T, -1, 1)
    left, right = ebits.astype(np.int32), qbits.astype(np.int32)
    hd = left.sum(1)[:, None] + right.sum(1)[None, :] - 2 * left @ right.T
    groups = masks(plan)
    metrics = {}
    for name, mask in groups.items():
        values = sim[mask]
        metrics[name] = {"cosine_mean": float(values.mean()), "cosine_std": float(values.std()),
                         "hamming": summary(hd[mask], 32)}
    g, n = groups["genuine_same_hand"], groups["impostor_different_person"]
    metrics["cosine_eer"] = eer(sim[g], sim[n])
    metrics["hamming_eer"] = eer(-hd[g], -hd[n])
    all_bits = np.concatenate([ebits, qbits])
    ones = all_bits.mean(0)
    metrics["code_health"] = dict(ones_fraction=float(all_bits.mean()), variable_bits=int(((ones > 0) & (ones < 1)).sum()),
                                   unique_enrollment_codes=len(np.unique(ebits, axis=0)),
                                   enrollment_codes=len(ebits), coordinate_ones_fraction=ones.tolist(),
                                   constant_probe_within_32=float((np.minimum(ebits.sum(1), 512 - ebits.sum(1)) <= 32).mean()))
    labels = np.asarray(plan["labels"])
    individual = []
    own = hd[labels, np.arange(len(labels))]
    for label, user in enumerate(plan["users"]):
        values = own[labels == label]
        individual.append(dict(**user, count=len(values), hamming_mean=float(values.mean()), within_32=float((values <= 32).mean())))
    metrics["per_hand"] = individual
    return metrics, hd, ebits, qbits


def evaluate_bch(embeddings, plan, bch, directory, log):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    distances, hd, enrolled, query = distance_metrics(embeddings, plan)
    helpers = bch.sketch(enrolled)
    a, q = np.indices(hd.shape)
    a, q = a.ravel(), q.ravel()
    exact = np.zeros(len(a), bool); valid_all = np.zeros(len(a), bool)
    start = time.perf_counter()
    for offset in range(0, len(a), 256):
        ai, qi = a[offset:offset+256], q[offset:offset+256]
        recovered, valid = bch.recover(query[qi], helpers[ai])
        valid_all[offset:offset+len(ai)] = valid
        exact[offset:offset+len(ai)] = valid & (recovered == enrolled[ai]).all(1)
        if offset % 2048 == 0 or offset + 256 >= len(a):
            done = min(offset+256, len(a))
            log(f"BCH {directory.name}: {done}/{len(a)} | ETA {(time.perf_counter()-start)/done*(len(a)-done):.1f}s")
    exact, valid_all = exact.reshape(hd.shape), valid_all.reshape(hd.shape)
    if not exact[hd <= 32].all():
        raise AssertionError("BCH failed within its advertised 32-error correction radius")
    outcomes = {}
    for name, mask in masks(plan).items():
        outcomes[name] = dict(count=int(mask.sum()), exact_registered_bits_recovered=float(exact[mask].mean()),
                              candidate_returned=float(valid_all[mask].mean()),
                              wrong_candidate=float((valid_all[mask] & ~exact[mask]).mean()))
    probes = np.concatenate([np.zeros_like(enrolled), np.ones_like(enrolled)])
    recovered, valid = bch.recover(probes, np.tile(helpers, (2, 1)))
    matched = (valid & (recovered == np.tile(enrolled, (2, 1))).all(1)).reshape(2, -1)
    outcomes["constant_probe_registered_bits_recovered"] = float(matched.any(0).mean())
    result = dict(n=512, t=32, threshold=0, enrollment="sign(mean of 5 unit embeddings)", query="sign(single unit embedding)",
                  distance=distances, bch=outcomes, full_cryptographic_FE=False,
                  interpretation="Exact registered-bit reconstruction; not a secret-key security estimate or full FE test")
    write_json(directory / "metrics.json", result)
    np.savez_compressed(directory / "private_codes.npz", enrollment=enrolled, query=query, query_labels=plan["labels"])
    np.savez_compressed(directory / "distances.npz", hamming=hd, exact_recovery=exact)
    np.savez_compressed(directory / "public_sketch.npz", helper=helpers)
    return result
