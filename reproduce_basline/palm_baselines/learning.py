"""Existing MDH/GMU/ITQ representations, with the palm experiment's batches."""
import time

import numpy as np
import torch

from scripts.common.runtime import write_csv, write_json
from scripts.palm_tau0.data import enrollment_plan
from reproduce_basline.models import NeuralHash, LinearHash, mdh_loss
from reproduce_basline.protocol import identity_batches
from reproduce_basline.evaluation import selection
from reproduce_basline.run import save
from reproduce_basline.palm_dcca.protocol import bank, metrics
from reproduce_basline.palm_unimodal.models import state_digest


NEURAL = ('mdh_fca', 'mdh_bla', 'gmu_mdh')
METHODS = NEURAL + ('itq', 'pca_sign')


def build(method, classes, seed):
    if method not in METHODS:
        raise ValueError('Unknown palm baseline')
    return NeuralHash(method,classes) if method in NEURAL else LinearHash(method,seed)


def sizes(model):
    count = sum(p.numel() for p in model.parameters())
    classifier = sum(p.numel() for p in model.classifier.parameters()) if hasattr(model,'classifier') else 0
    return dict(training_parameters=count, inference_parameters=count-classifier,
                stored_linear_coefficients=sum(b.numel() for b in model.buffers()) if isinstance(model,LinearHash) else 0)


def train(data,args,directory,method,seed,classes,reporter,completed,total,start):
    torch.manual_seed(seed)
    model = build(method,classes,seed)
    base = dict(condition=method,seed=seed,classes=classes,
                initial_state_sha256=state_digest(model),**sizes(model))
    save(directory/'initial.pt',model,base)
    opt = torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=1e-5)
    val = bank(data,data.plans['val'])
    best, selected, history = None, None, []
    for epoch in range(args.epochs+1):
        losses = []
        if epoch:
            model.train()
            model.beta.fill_([1.,2.,5.,10.][min(3,(epoch-1)*4//args.epochs)])
            plan = enrollment_plan(data.rows,data.split['train'],seed=2000+epoch)
            x = bank(data,plan)
            batches = identity_batches(plan,args.batch_size,args.train_rounds,
                np.random.default_rng(np.random.SeedSequence([seed,epoch,47])))
            for uid,qid in batches:
                uid,qid = torch.as_tensor(uid),torch.as_tensor(qid)
                raw = model(torch.cat((x['ef'][uid],x['qf'][qid])),
                            torch.cat((x['ep'][uid],x['qp'][qid])))
                loss,parts = mdh_loss(model,raw,torch.cat((uid,uid)),.01,.01)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{method} seed={seed} epoch={epoch}')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                losses.append({k:float(v.detach()) for k,v in dict(loss=loss,**parts).items()})
        value = metrics(model,val,data.plans['val'])
        key,reasons = selection(value,args)
        meta = dict(**base,epoch=epoch,beta=float(model.beta),validation=value,
                    validation_guard_passed=not reasons,guard_failures=reasons,selection_key=list(key))
        if epoch==0:
            write_json(directory/'epoch0_diagnostic.json',meta)
        elif best is None or key>best:
            best, selected = key,meta
            save(directory/'best.pt',model,meta)
            write_json(directory/'best.json',meta)
        history.append(dict(epoch=epoch,beta=float(model.beta),
            **{k:float(np.mean([v[k] for v in losses])) if losses else None
               for k in ('loss','ce','quantization','balance')},
            validation_hd=value['genuine']['mean'],validation_within32=value['genuine']['within_t'],
            validation_far=value['impostor']['within_t'],guard_passed=not reasons))
        if epoch%10==0 or epoch==args.epochs:
            write_csv(directory/'history.csv',list(history[0]),history)
            done = completed+epoch
            reporter.update(dict(stage='training',detail=f'{method} seed={seed}',done=done,total=total,
                validation=value,eta_seconds=(time.perf_counter()-start)/done*(total-done) if done else None),True)
    return dict(**selected,checkpoint=str(directory/'best.pt'))


def calibration_pool(data,rounds=8):
    """TRAIN only, equal weight per hand and equal enrollment/query mass.

    Registration plans are the same as the first eight neural training epochs.
    No labels enter PCA/ITQ; identities only balance the sampling pool.
    """
    samples, details = [], []
    rng = np.random.default_rng(614)
    for epoch in range(1,rounds+1):
        plan = enrollment_plan(data.rows,data.split['train'],seed=2000+epoch)
        used = set(np.asarray(plan['enrollment']).ravel()) | set(plan['query'])
        if not all(data.rows[i]['person'] in data.split['train'] for i in used):
            raise ValueError('PCA pool includes a held-out person')
        x = bank(data,plan)
        labels = np.asarray(plan['labels'])
        qid = np.asarray([rng.choice(np.flatnonzero(labels==i)) for i in range(len(plan['users']))])
        samples += [torch.cat((x['ef'],x['ep']),1),torch.cat((x['qf'][qid],x['qp'][qid]),1)]
        details.append(dict(plan=plan,selected_query_rows=qid.tolist()))
    return torch.cat(samples),details
