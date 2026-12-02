"""Shared held-out pairs and actual BCH decoding for single-input models."""
from pathlib import Path
import time

import numpy as np
import torch

from scripts.common.runtime import write_json
from scripts.palm_tau0.metrics import masks
from reproduce_basline.palm_dcca.protocol import bank, distances
from .models import input_from_bank


@torch.no_grad()
def codes(model, x, batch_size=128):
    model.eval()
    return np.concatenate([(model(x[i:i+batch_size]) >= 0).to(torch.uint8).numpy()
                           for i in range(0, len(x), batch_size)])


def validation_metrics(model, x, condition, plan):
    e = codes(model, input_from_bank(x, condition, 'e'))
    q = codes(model, input_from_bank(x, condition, 'q'))
    return distances(e, q, plan)[0]


def evaluate(model, data, condition, bch, directory, reporter):
    directory = Path(directory); directory.mkdir(parents=True)
    plan = data.plans['test']; x = bank(data, plan)
    enrolled = codes(model, input_from_bank(x, condition, 'e'))
    query = codes(model, input_from_bank(x, condition, 'q'))
    metric, hd = distances(enrolled, query, plan)
    helpers = bch.sketch(enrolled)
    ai, qi = np.indices(hd.shape); ai, qi = ai.ravel(), qi.ravel()
    exact, valid = np.zeros(len(ai), bool), np.zeros(len(ai), bool)
    start = time.perf_counter()
    for offset in range(0, len(ai), 256):
        a, q = ai[offset:offset+256], qi[offset:offset+256]
        recovered, found = bch.recover(query[q], helpers[a])
        valid[offset:offset+len(a)] = found
        exact[offset:offset+len(a)] = found & (recovered == enrolled[a]).all(1)
        done = min(offset+256, len(ai))
        reporter.update(dict(stage='BCH', detail=directory.name, done=done, total=len(ai),
            eta_seconds=(time.perf_counter()-start)/done*(len(ai)-done)))
    exact, valid = exact.reshape(hd.shape), valid.reshape(hd.shape)
    if not exact[hd <= 32].all():
        raise AssertionError('BCH failed within its guaranteed radius')
    result = {name:dict(count=int(mask.sum()), exact_recovery=float(exact[mask].mean()),
                       candidate_returned=float(valid[mask].mean()),
                       wrong_candidate=float((valid[mask] & ~exact[mask]).mean()))
              for name,mask in masks(plan).items()}
    guesses = np.concatenate((np.zeros_like(enrolled), np.ones_like(enrolled)))
    recovered, found = bch.recover(guesses, np.tile(helpers, (2,1)))
    success = found & (recovered == np.tile(enrolled, (2,1))).all(1)
    result['constant_probe'] = float(success.reshape(2,-1).any(0).mean())
    write_json(directory/'metrics.json', dict(condition=condition, distance=metric, bch=result,
        n=512, t=32, threshold=0, full_FE=False, stored_personal_threshold=False,
        note='Single-modality learned hash; exact enrolled-bit reconstruction, not a cryptographic security estimate.'))
    np.savez_compressed(directory/'private_codes.npz', enrollment=enrolled, query=query, labels=plan['labels'])
    np.savez_compressed(directory/'distances.npz', hamming=hd, exact=exact)
    np.savez_compressed(directory/'public_sketch.npz', helper=helpers)
    return dict(genuine_hd=metric['genuine']['mean'], genuine_within32=metric['genuine']['within_t'],
        genuine_exact_BCH=result['genuine_same_hand']['exact_recovery'],
        impostor_hd=metric['impostor']['mean'], impostor_exact_BCH=result['impostor_different_person']['exact_recovery'],
        same_person_other_hand_exact_BCH=result['same_person_other_hand']['exact_recovery'],
        eer=metric['eer_discrete'], variable_bits=metric['variable_bits'], constant_probe=result['constant_probe'],
        genuine_count=result['genuine_same_hand']['count'], impostor_count=result['impostor_different_person']['count'],
        evaluation_dir=str(directory))
