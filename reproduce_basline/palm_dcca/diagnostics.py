"""TRAIN-only CCA fitting; held-out correlations and person-cluster controls."""
import numpy as np
import torch

from reproduce_basline.dcca_fusion.cca import fit_canonical


def correlations(a,b):
    a,b = a-a.mean(0),b-b.mean(0)
    scale = np.sqrt((a*a).sum(0)*(b*b).sum(0))
    valid = scale > 1e-12
    c = np.divide((a*b).sum(0),scale,out=np.zeros_like(scale),where=valid)
    return np.clip(c,-1,1),int(valid.sum())


def describe(a,b):
    c,valid = correlations(a,b)
    return dict(mean=float(c.mean()),top5_train_directions_mean=float(c[:5].mean()),
                per_component=c.tolist(), valid_components=valid, rows=len(a))


def person_shuffle(rows,rng):
    """Move entire person blocks, keeping hand and capture index when available.

    A removed duplicate capture is replaced by the donor's nearest capture.
    This is an explicit null diagnostic, never input to fitting or training.
    """
    people = sorted({r['person'] for r in rows})
    donor = rng.permutation(people)
    while any(a==b for a,b in zip(people,donor)):
        donor = rng.permutation(people)
    mapping = dict(zip(people,donor))
    groups = {}
    for i,r in enumerate(rows):
        groups.setdefault((r['person'],r['hand']),[]).append(i)
    result = []
    for r in rows:
        pool = groups[(mapping[r['person']],r['hand'])]
        result.append(min(pool,key=lambda i: abs(rows[i]['capture']-r['capture'])))
    return np.asarray(result)


def capture_shuffle(rows,rng):
    result = np.arange(len(rows))
    for identity in sorted({r['identity'] for r in rows}):
        ids = np.asarray([i for i,r in enumerate(rows) if r['identity']==identity])
        # Nonzero cyclic shift ensures no unchanged capture when N > 1.
        result[ids] = np.roll(ids,int(rng.integers(1,len(ids)))) if len(ids)>1 else ids
    return result


def audit(left,right,data,ridge=.001,components=32):
    train = data.indices['train']
    fitted = fit_canonical(left[train],right[train],ridge,components)
    arrays = [(x.double()-fitted['mean_'+side])@fitted['weight_'+side]
              for x,side in ((left,'left'),(right,'right'))]
    a,b = [x.numpy() for x in arrays]
    output = dict(directions_fit='train_only', test_refit=False, components=components,
                  train_regularized_correlations=fitted['train_regularized_correlations'].tolist(), splits={})
    for split,ids in data.indices.items():
        result = describe(a[ids],b[ids])
        if split in data.plans:
            q = data.plans[split]['query']
            result['query_only'] = describe(a[q],b[q])
        output['splits'][split] = result
    ids = data.indices['test']
    rows = [data.rows[i] for i in ids]
    x,y = a[ids],b[ids]
    rng = np.random.default_rng(6215)
    wrong = [float(correlations(x,y[person_shuffle(rows,rng)])[0].mean()) for _ in range(100)]
    within = [float(correlations(x,y[capture_shuffle(rows,rng)])[0].mean()) for _ in range(100)]
    groups = [np.asarray([i for i,r in enumerate(rows) if r['person']==p]) for p in data.split['test']]
    boot = []
    for _ in range(500):
        selected = np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        boot.append(float(correlations(x[selected],y[selected])[0].mean()))
    def distribution(values):
        return dict(mean=float(np.mean(values)),std=float(np.std(values)),
                    interval95=np.quantile(values,[.025,.975]).tolist())
    output['test_controls'] = dict(other_person_shuffle=distribution(wrong),
        within_hand_capture_shuffle=distribution(within),person_bootstrap=distribution(boot),
        null_pairing_note='100 whole-person derangements, same hand and nearest available capture; not training.',
        bootstrap_note='500 resamples of 20 TEST people; repeated hands/captures stay clustered.')
    identities = sorted({r['identity'] for r in rows})
    xa = np.stack([x[[i for i,r in enumerate(rows) if r['identity']==u]].mean(0) for u in identities])
    ya = np.stack([y[[i for i,r in enumerate(rows) if r['identity']==u]].mean(0) for u in identities])
    output['test_hand_means'] = describe(xa,ya)
    return output,fitted


@torch.no_grad()
def linear_reference(data,components=32):
    """Dimension-matched raw-embedding reference: independent TRAIN PCA -> CCA."""
    projections,transforms = [],{}
    for name,raw in zip(('palmprint','palmvein'),data.embeddings):
        raw = torch.from_numpy(raw).double()*np.sqrt(512)
        train = raw[data.indices['train']]
        mean = train.mean(0)
        _,_,vh = torch.linalg.svd(train-mean,full_matrices=False)
        weight = vh[:components].T
        projections.append((raw-mean)@weight)
        transforms[name+'_mean'],transforms[name+'_weight'] = mean,weight
    result,fitted = audit(*projections,data,components=components)
    result['method'] = 'Frozen embeddings -> TRAIN PCA32 per modality -> TRAIN regularized CCA32'
    return result,dict(**transforms,**fitted)
