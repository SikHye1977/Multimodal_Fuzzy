"""Actual BCH reconstruction with the same pairs and replacement probes as DCCA."""
import time

import numpy as np

from scripts.common.runtime import write_json
from scripts.palm_tau0.metrics import masks
from reproduce_basline.evaluation import infer
from reproduce_basline.palm_dcca.protocol import bank,distances


def evaluate(model,data,bch,dest,reporter):
    dest.mkdir(parents=True)
    plan = data.plans['test']
    x = bank(data,plan)
    enrolled,query = infer(model,x['ef'],x['ep']),infer(model,x['qf'],x['qp'])
    value,hd = distances(enrolled,query,plan)
    helpers = bch.sketch(enrolled)
    ai,qi = np.indices(hd.shape)
    ai,qi = ai.ravel(),qi.ravel()
    exact,valid = np.zeros(len(ai),bool),np.zeros(len(ai),bool)
    started = time.perf_counter()
    for offset in range(0,len(ai),256):
        a,q = ai[offset:offset+256],qi[offset:offset+256]
        recovered,found = bch.recover(query[q],helpers[a])
        valid[offset:offset+len(a)] = found
        exact[offset:offset+len(a)] = found & (recovered==enrolled[a]).all(1)
        done = min(offset+256,len(ai))
        reporter.update(dict(stage='BCH',detail=dest.name,done=done,total=len(ai),
            eta_seconds=(time.perf_counter()-started)/done*(len(ai)-done)))
    exact,valid = exact.reshape(hd.shape),valid.reshape(hd.shape)
    if not exact[hd<=32].all():
        raise AssertionError('BCH failed within t=32')
    bch_metrics = {name:dict(count=int(mask.sum()),exact_recovery=float(exact[mask].mean()),
        wrong_candidate=float((valid[mask]&~exact[mask]).mean())) for name,mask in masks(plan).items()}
    guesses = np.concatenate((np.zeros_like(enrolled),np.ones_like(enrolled)))
    recovered,found = bch.recover(guesses,np.tile(helpers,(2,1)))
    success = found & (recovered==np.tile(enrolled,(2,1))).all(1)
    bch_metrics['constant_probe'] = float(success.reshape(2,-1).any(0).mean())
    labels = np.asarray(plan['labels'])
    people = np.asarray([plan['users'][i]['person'] for i in labels])
    rng = np.random.default_rng(1851)
    partner = np.asarray([rng.choice(np.flatnonzero(people!=person)) for person in people])
    probes = {}
    for name,(f,p) in dict(replace_palmprint=(x['qf'][partner],x['qp']),
                          replace_palmvein=(x['qf'],x['qp'][partner])).items():
        bits = infer(model,f,p)
        recovered,found = bch.recover(bits,helpers[labels])
        success = found & (recovered==enrolled[labels]).all(1)
        probes[name] = dict(count=len(bits),exact_recovery=float(success.mean()),
                           mean_hamming=float((bits!=enrolled[labels]).sum(1).mean()))
    np.savez_compressed(dest/'private_codes.npz',enrollment=enrolled,query=query,labels=labels)
    np.savez_compressed(dest/'distances.npz',hamming=hd,exact=exact)
    np.savez_compressed(dest/'public_sketch.npz',helper=helpers)
    write_json(dest/'metrics.json',dict(distance=value,bch=bch_metrics,modality_probes=probes,
        n=512,t=32,threshold=0,full_FE=False,stored_personal_threshold=False,
        note='Exact enrolled-bit reconstruction; not a full FE or public-helper security proof.'))
    return dict(genuine_hd=value['genuine']['mean'],genuine_within32=value['genuine']['within_t'],
        genuine_exact_BCH=bch_metrics['genuine_same_hand']['exact_recovery'],
        impostor_hd=value['impostor']['mean'],impostor_exact_BCH=bch_metrics['impostor_different_person']['exact_recovery'],
        same_person_other_hand_exact_BCH=bch_metrics['same_person_other_hand']['exact_recovery'],
        eer=value['eer_discrete'],variable_bits=value['variable_bits'],constant_probe=bch_metrics['constant_probe'],
        genuine_count=bch_metrics['genuine_same_hand']['count'],
        impostor_count=bch_metrics['impostor_different_person']['count'],
        replace_palmprint=probes['replace_palmprint']['exact_recovery'],
        replace_palmvein=probes['replace_palmvein']['exact_recovery'],evaluation_dir=str(dest))
