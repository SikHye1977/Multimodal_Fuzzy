"""Change only the information fed to the two independently weighted branches."""
import copy

import numpy as np


MODALITIES = {'pv': 'palmvein', 'pp': 'palmprint'}


class SameModalityData:
    """Read-only view: both branches see the SAME capture/registration mean.

    This is not two captures, additional enrollment images, or augmentation.
    The original paired metadata and person-disjoint plans are retained.
    """
    def __init__(self, data, modality):
        if modality not in MODALITIES:
            raise ValueError('Expected pv or pp')
        self.original = data
        embedding = data.embeddings[0 if modality == 'pp' else 1]
        self.embeddings = (embedding, embedding)

    def __getattr__(self, name):
        return getattr(self.original, name)


def configure(args, reference):
    if args.threads < 1 or args.bootstrap < 1:
        raise ValueError('Threads and bootstrap count must be positive')
    if not args.modalities or len(set(args.modalities)) != len(args.modalities):
        raise ValueError('Need distinct modalities')
    original = reference.config['arguments']
    for key in ('epochs', 'seeds', 'batch_size', 'train_rounds', 'lr', 'cca_weights',
                'max_far', 'min_impostor_mean', 'min_variable_bits', 'max_constant_probe'):
        setattr(args, key, copy.deepcopy(original[key]))
    args.cca_weights = sorted(args.cca_weights)
    args.fixed_weight = reference.lock['selected_weights']['concat']
    if (not args.cca_weights or len(set(args.cca_weights)) != len(args.cca_weights)
            or any(not np.isfinite(w) or w <= 0 for w in args.cca_weights)
            or args.fixed_weight not in args.cca_weights):
        raise ValueError('Invalid reference DCCA search/fixed weight')
    if args.source_run is None:
        from pathlib import Path
        args.source_run = Path(original['source_run'])
    for name in ('source_run', 'reference_run', 'output_dir'):
        setattr(args, name, getattr(args, name).resolve())
    if args.smoke:
        args.epochs, args.train_rounds, args.seeds = 2, 1, args.seeds[:1]
        args.bootstrap = min(args.bootstrap, 20)


def select_endpoints(records, modalities, seeds, weights, fixed_weight):
    """All decisions use VALIDATION only, with the reference lambda rule.

    For each modality report zero, the fusion's pre-locked lambda, and the
    independently VAL-tuned lambda. A coincident fixed/tuned checkpoint is an
    alias, never another independent experimental replicate.
    """
    expected = {(m, s, w) for m in modalities for s in seeds for w in [0.] + list(weights)}
    observed = [(r['modality'], r['seed'], r['cca_weight']) for r in records]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError('Missing or duplicate modality/seed/lambda candidate')
    if fixed_weight not in weights:
        raise ValueError('Fixed lambda must belong to the original search grid')
    endpoints, choices, audit = [], {}, {}
    for modality in modalities:
        options = []
        for weight in weights:
            members = [r for r in records if r['modality'] == modality and r['cca_weight'] == weight]
            mean = lambda key: float(np.mean([r['validation'][key] for r in members]))
            passes = sum(r['guard_passed'] for r in members)
            if passes:
                key = (passes, mean('genuine_macro_within_t'), -mean('genuine_macro_hamming'),
                       -mean('eer_discrete'), -weight)
            else:
                key = (0, -float(np.mean([r['validation']['impostor']['within_t'] for r in members])),
                       -mean('eer_discrete'), -mean('genuine_macro_hamming'), -weight)
            options.append(dict(cca_weight=weight, runs=len(members), key=list(key)))
        selected = max(options, key=lambda option: option['key'])['cca_weight']
        choices[modality], audit[modality] = selected, options
        for kind, weight in (('zero', 0.), ('fixed', fixed_weight), ('tuned', selected)):
            for seed in seeds:
                record = next(r for r in records if
                              (r['modality'], r['seed'], r['cca_weight']) == (modality, seed, weight))
                endpoints.append(dict(record, condition=f'{modality}_{kind}', selection_kind=kind))
    return endpoints, choices, audit
