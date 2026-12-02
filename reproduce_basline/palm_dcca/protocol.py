"""Reuse the LaKNet person split and the exact five-shot baseline plans."""
import json
from pathlib import Path

import numpy as np
import torch

from scripts.common.runtime import sha256
from scripts.palm_tau0.metrics import normalize, masks, eer
from reproduce_basline.evaluation import infer, summary


class Data:
    def __init__(self, root):
        self.root = Path(root)
        read = lambda name: json.loads((self.root/name).read_text())
        if read('status.json')['stage'] != 'completed' or read('final_results.json')['smoke_only']:
            raise ValueError('A completed, non-smoke LaKNet run is required')
        self.rows, self.split, self.plans = read('manifest.json'), read('split.json'), read('plans.json')
        self.embeddings = []
        names = ['manifest.json', 'split.json', 'plans.json', 'best_backbone.pt',
                 'provenance.json', 'selection_locked.json', 'final_results.json',
                 'compnet_embeddings.npz', 'laknet_embeddings.npz']
        self.hashes = {str(self.root/n): sha256(self.root/n) for n in names}
        for name in ('compnet_embeddings.npz', 'laknet_embeddings.npz'):
            with np.load(self.root/name, allow_pickle=False) as cache:
                x = cache['embeddings'].copy()
                assert np.array_equal(cache['indices'], np.arange(len(self.rows)))
                assert cache['person'].tolist() == [r['person'] for r in self.rows]
                assert cache['hand'].tolist() == [r['hand'] for r in self.rows]
            if x.shape != (len(self.rows), 512) or not np.isfinite(x).all():
                raise ValueError('Invalid cached embeddings')
            if not np.allclose(np.linalg.norm(x, axis=1), 1., atol=1e-5):
                raise ValueError('Expected frozen unit embeddings')
            self.embeddings.append(x)
        self.indices = {s: np.asarray([i for i,r in enumerate(self.rows) if r['person'] in people])
                        for s,people in self.split.items()}
        if sum(map(len,self.indices.values())) != len(self.rows):
            raise ValueError('Incomplete person split')
        for a,b in (('train','val'),('train','test'),('val','test')):
            if set(self.split[a]) & set(self.split[b]):
                raise ValueError('People overlap across splits')
        for s,p in self.plans.items():
            registered = np.asarray(p['enrollment']).ravel()
            assert len(set(registered) & set(p['query'])) == 0
            assert set(registered) | set(p['query']) == set(self.indices[s])
            assert p['enrollment_count'] == 5
            for label,indices in enumerate(p['enrollment']):
                assert all(self.rows[i]['identity'] == p['users'][label]['identity'] for i in indices)
            assert all(self.rows[i]['identity'] == p['users'][label]['identity']
                       for i,label in zip(p['query'],p['labels']))

    def unchanged(self):
        return all(sha256(path) == digest for path,digest in self.hashes.items())


def bank(data, plan):
    result = {}
    for suffix,embedding in zip(('f','p'),data.embeddings):
        # Average input embeddings BEFORE the nonlinear projection/fusion.
        result['e'+suffix] = torch.from_numpy(normalize(np.stack(
            [embedding[index].mean(0) for index in plan['enrollment']])))
        result['q'+suffix] = torch.from_numpy(embedding[plan['query']].copy())
    return result


def distances(enrolled, query, plan):
    e,q = enrolled.astype(np.int32),query.astype(np.int32)
    hd = e.sum(1)[:,None] + q.sum(1)[None,:] - 2*e@q.T
    groups = masks(plan)
    result = {name: summary(hd[mask],32) for name,mask in groups.items()}
    result['genuine'] = result['genuine_same_hand']
    result['impostor'] = result['impostor_different_person']
    labels = np.asarray(plan['labels'])
    own = hd[labels,np.arange(len(labels))]
    result['genuine_macro_within_t'] = float(np.mean([(own[labels==i] <= 32).mean() for i in range(len(enrolled))]))
    result['genuine_macro_hamming'] = float(np.mean([own[labels==i].mean() for i in range(len(enrolled))]))
    result['eer_discrete'] = eer(-hd[groups['genuine_same_hand']],-hd[groups['impostor_different_person']])['eer']
    all_bits = np.concatenate((enrolled,query))
    result.update(variable_bits=int((all_bits.min(0) != all_bits.max(0)).sum()),
                  ones_fraction=float(all_bits.mean()), unique_enrolled_codes=len(np.unique(enrolled,axis=0)),
                  constant_probe_within_t=float((np.minimum(enrolled.sum(1),512-enrolled.sum(1))<=32).mean()))
    return result,hd


def metrics(model, x, plan):
    e,q = infer(model,x['ef'],x['ep']),infer(model,x['qf'],x['qp'])
    return distances(e,q,plan)[0]
