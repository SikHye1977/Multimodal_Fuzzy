"""Four capture rotations, exact BCH reconstruction, and all one-sided swaps."""
from pathlib import Path
import time

import numpy as np
import torch
from reproduce_basline.evaluation import infer, matrices, summary, evaluate
from scripts.common.runtime import write_json


def distance_many(model, banks, plans, t=32):
    distances, enrolled, query, genuine_by_person = {}, [], [], []
    for x, plan in zip(banks, plans):
        e, q = infer(model, x['ef'], x['ep']), infer(model, x['qf'], x['qp'])
        d, masks = matrices(e, q, plan)
        for key, mask in masks.items():
            distances.setdefault(key, []).append(d[mask])
        enrolled.append(e); query.append(q)
        labels = np.asarray(plan['labels'])
        own = d[labels, np.arange(len(labels))]
        genuine_by_person.append([float((own[labels == i] <= t).mean()) for i in range(len(e))])
    distances = {k: np.concatenate(v) for k, v in distances.items()}
    result = {key: summary(value, t) for key, value in distances.items()}
    g, imp = distances['genuine'], distances['impostor']
    fars = np.r_[0., np.bincount(imp, minlength=513).cumsum()/len(imp)]
    frrs = np.r_[1., 1-np.bincount(g, minlength=513).cumsum()/len(g)]
    index = np.argmin(abs(fars-frrs))
    all_bits = np.concatenate(enrolled+query)
    all_enrolled = np.concatenate(enrolled)
    result.update(genuine_macro_within_t=float(np.mean(genuine_by_person)),
        genuine_macro_hamming=float(g.mean()), eer_discrete=float((fars[index]+frrs[index])/2),
        variable_bits=int(np.count_nonzero(all_bits.min(0) != all_bits.max(0))),
        ones_fraction=float(all_bits.mean()),
        unique_enrolled_fraction=float(np.mean([len(np.unique(e, axis=0))/len(e) for e in enrolled])),
        constant_probe_within_t=float((np.minimum(all_enrolled.sum(1), 512-all_enrolled.sum(1)) <= t).mean()),
        rotation_count=len(plans), real_people=len(plans[0]['users']))
    return result


def weighted_rate(items, name, metric):
    count = sum(item[name]['count'] for item in items)
    return (sum(item[name]['count']*(item[name][metric] or 0) for item in items)/count) if count else None


def all_swaps(model, x, plan, bch, callback=None):
    enrolled = infer(model, x['ef'], x['ep'])
    helpers = bch.sketch(enrolled)
    own = np.asarray(plan['labels'])
    left, right = np.where(own[:, None] != own[None, :])
    # There is exactly one query per person per rotation, with no participant reuse.
    results = {}
    for name in ('replaced_face', 'replaced_finger'):
        correct, found, total_hd = 0, 0, 0
        started = time.perf_counter()
        for start in range(0, len(left), 256):
            a, b = left[start:start+256], right[start:start+256]
            face = x['qf'][b if name == 'replaced_face' else a]
            finger = x['qp'][a if name == 'replaced_face' else b]
            bits = infer(model, face, finger)
            recovered, valid = bch.recover(bits, helpers[own[a]])
            correct += int((valid & (recovered == enrolled[own[a]]).all(1)).sum())
            found += int(valid.sum())
            total_hd += int((bits != enrolled[own[a]]).sum())
            done = start+len(a)
            if callback:
                callback(dict(stage='all_one_sided_swaps', detail=name, done=done, total=len(left),
                              eta_seconds=(time.perf_counter()-started)/done*(len(left)-done)))
        results[name] = dict(count=len(left), exact_recovery=correct/len(left),
                             candidate_returned=found/len(left), mean_hamming=total_hd/len(left))
    return results


def evaluate_many(model, banks, plans, bch, directory, callback=None):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    fold_results, probes, own_successes = [], [], []
    for i, (x, plan) in enumerate(zip(banks, plans)):
        value = evaluate(model, x, plan, bch, directory/f'rotation{i}', f'rotation{i}', callback)
        fold_results.append(value)
        probes.append(all_swaps(model, x, plan, bch, callback))
        with np.load(directory/f'rotation{i}/codes_private.npz', allow_pickle=False) as z:
            e, q = z['enrolled'], z['query']
        recovered, valid = bch.recover(q, bch.sketch(e)[plan['labels']])
        own_successes.append(valid & (recovered == e[plan['labels']]).all(1))
    bchs = [v['bch'] for v in fold_results]
    rates = {}
    for group in ('genuine', 'impostor', 'different_fingerprint_people'):
        rates[group] = dict(count=sum(item[group]['count'] for item in bchs),
            **{metric: weighted_rate(bchs, group, metric) for metric in ('exact_recovery', 'wrong_candidate', 'candidate_returned')})
    rates['constant_probe_exact_recovery'] = float(np.mean([v['constant_probe_exact_recovery'] for v in bchs]))
    swap_rates = {}
    for name in ('replaced_face', 'replaced_finger'):
        swap_rates[name] = dict(count=sum(v[name]['count'] for v in probes),
            **{metric: weighted_rate(probes, name, metric) for metric in ('exact_recovery', 'mean_hamming', 'candidate_returned')})
    per_person = np.mean(own_successes, axis=0)
    rng = np.random.default_rng(942)
    bootstrap = per_person[rng.integers(0, len(per_person), size=(2000, len(per_person)))].mean(1)
    result = dict(distance=distance_many(model, banks, plans), bch=rates, all_swaps=swap_rates,
        genuine_person_bootstrap_95ci=np.quantile(bootstrap, [.025, .975]).tolist(),
        uncertainty_note='Cluster bootstrap over real people within this fixed mapping/model; four rotations are correlated.',
        missing_modality={name: float(np.mean([v['modality_probes'][name]['exact_recovery'] for v in fold_results]))
                          for name in ('missing_face', 'missing_finger')},
        full_FE=False, representation_bits=512, bch_t=32, helper_storage_bits_per_enrollment=640,
        saved_user_tau_bits=0, same_person_modalities=False)
    write_json(directory/'metrics.json', result)
    write_json(directory/'all_swap_metrics.json', probes)
    np.savez_compressed(directory/'genuine_person_private.npz', success_by_rotation=np.asarray(own_successes))
    return result
