"""Correlation generalization audit; fitting never uses held-out participants."""
import numpy as np
import torch

from reproduce_basline.dryad.data import make_plan, bank
from .cca import fit_canonical, pearson_in_fixed_directions


@torch.no_grad()
def fit_train_directions(model, data, users, args):
    model.eval()
    # One enrollment mean and one disjoint query for every TRAIN identity.
    # This is a diagnostic calibration set, not another training objective.
    plan = make_plan(data, users, 'train', args.sample_seed, epoch=1)
    x = bank(data, plan, args.device)
    labels = np.asarray(plan['labels'])
    rng = np.random.default_rng(9102)
    rows = [int(rng.choice(np.flatnonzero(labels == i))) for i in range(len(users))]
    u, v = model.project(torch.cat((x['ef'], x['qf'][rows])),
                         torch.cat((x['ep'], x['qp'][rows])))
    fitted = fit_canonical(u, v, args.cca_ridge, args.cca_components)
    return fitted, dict(fit_split='train', real_people=len(users), rows=len(u),
                        selected_query_rows=rows, protocol=plan)


@torch.no_grad()
def correlation_audit(model, banks, fitted):
    model.eval()
    records = []
    for fold, x in enumerate(banks):
        for kind, fk, pk in (('enrollment', 'ef', 'ep'), ('query', 'qf', 'qp')):
            values = model.forward_details(x[fk], x[pk])
            u, v = values['face'], values['finger']
            matched = pearson_in_fixed_directions(u, v, fitted)
            # One row per person in each evaluation rotation; cyclic shifts
            # have no fixed points. This shuffle affects diagnostics only.
            offsets = sorted({1, max(1, len(v)//3), max(1, len(v)//2)})
            shuffled = [pearson_in_fixed_directions(u, torch.roll(v, shift, 0), fitted)
                        ['mean_signed_correlation'] for shift in offsets]
            records.append(dict(rotation=fold, kind=kind, matched=matched,
                shuffled_mean=float(np.mean(shuffled)), shuffled_offsets=offsets,
                face_coordinate_std=float(u.std(0, unbiased=False).mean()),
                finger_coordinate_std=float(v.std(0, unbiased=False).mean()),
                gate_face_mean=float(values['gate'].mean()) if values['gate'] is not None else None))
    return dict(
        matched_mean=float(np.mean([r['matched']['mean_signed_correlation'] for r in records])),
        shuffled_mean=float(np.mean([r['shuffled_mean'] for r in records])),
        records=records, directions_fit_split='train', refit_on_evaluation=False,
        note='Signed held-out Pearson correlations in TRAIN-fitted canonical directions. '
             'Enrollment/query and four rotations are repeated observations of the same people. '
             'Not the training mini-batch DCCA score and not a security metric.')
