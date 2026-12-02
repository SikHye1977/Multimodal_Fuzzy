"""A/B Concat and C/D Gated, each with/without a regularized DCCA objective."""
import argparse
from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from scripts.common.paths import ROOT
from scripts.common.runtime import duration, sha256, write_csv, write_json
from reproduce_basline.run import save, restore
from reproduce_basline.bch import BCHSketch
from reproduce_basline.evaluation import selection
from reproduce_basline.dryad.data import Data, participants, make_plan, bank, identity_batches
from reproduce_basline.dryad.evaluation import distance_many, evaluate_many
from reproduce_basline.dryad.prepare import DEFAULT_CACHE
from reproduce_basline.dryad.run import snapshot as snapshot_dependencies, result_row
from .models import DCCAFusionHash, ModelConfig
from .models import objective
from .diagnostics import fit_train_directions, correlation_audit
from .reporting import write_report


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--face-cache', type=Path, default=ROOT/'feature_extractors/results/full_dataset_check/face_embeddings.npz')
    p.add_argument('--finger-cache', type=Path, default=DEFAULT_CACHE/'fingerprint_embeddings.npz')
    p.add_argument('--output-dir', type=Path, default=ROOT/'reproduce_basline/results')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--seeds', type=int, nargs='+', default=[17, 29, 43])
    p.add_argument('--pairing-seeds', type=int, nargs='+', default=[17, 29, 43])
    p.add_argument('--split-seed', type=int, default=2026)
    p.add_argument('--sample-seed', type=int, default=2026)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=32, help='Identities per batch; enroll+query yields 2B paired rows')
    p.add_argument('--train-rounds', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--quantization-weight', type=float, default=.01)
    p.add_argument('--balance-weight', type=float, default=.01)
    p.add_argument('--projection-hidden', type=int, default=128)
    p.add_argument('--projection-dim', type=int, default=32)
    p.add_argument('--hash-hidden', type=int, default=512)
    p.add_argument('--cca-components', type=int, default=None, help='Default: all projection coordinates')
    p.add_argument('--cca-ridge', type=float, default=1e-3)
    p.add_argument('--cca-weights', type=float, nargs='+', default=[.01, .1, 1.],
                   help='Positive candidates; one global lambda/fusion chosen across VALIDATION runs. Zero controls always run.')
    p.add_argument('--max-far', type=float, default=.001)
    p.add_argument('--min-impostor-mean', type=float, default=96.)
    p.add_argument('--min-variable-bits', type=int, default=256)
    p.add_argument('--max-constant-probe', type=float, default=.01)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--smoke', action='store_true')
    return p


def validate(args):
    if args.cca_components is None:
        args.cca_components = args.projection_dim
    for name in ('epochs', 'train_rounds', 'threads', 'projection_hidden', 'projection_dim', 'hash_hidden'):
        if getattr(args, name) < 1:
            raise ValueError('Invalid '+name)
    if args.batch_size < 2 or not 1 <= args.cca_components <= args.projection_dim:
        raise ValueError('Invalid batch/component count')
    for name in ('lr', 'cca_ridge'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError('Invalid '+name)
    for name in ('weight_decay', 'quantization_weight', 'balance_weight'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            raise ValueError('Invalid '+name)
    if not args.cca_weights or len(set(args.cca_weights)) != len(args.cca_weights):
        raise ValueError('Need distinct positive CCA weights')
    if any(not math.isfinite(w) or w <= 0 for w in args.cca_weights):
        raise ValueError('CCA candidates must be finite and positive; controls use zero automatically')
    args.cca_weights = sorted(args.cca_weights)
    for values in (args.seeds, args.pairing_seeds):
        if not values or len(values) != len(set(values)):
            raise ValueError('Empty/duplicated seeds')
    if min(args.seeds+args.pairing_seeds+[args.split_seed, args.sample_seed]) < 0:
        raise ValueError('Negative seed')
    if not 0 <= args.max_far <= 1 or not 0 <= args.max_constant_probe <= 1:
        raise ValueError('Invalid acceptance limits')
    if not 0 <= args.min_variable_bits <= 512 or not 0 <= args.min_impostor_mean <= 512:
        raise ValueError('Invalid distance/bit limits')
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu; no drivers/packages are changed.')


class Reporter:
    def __init__(self, output, smoke):
        self.output, self.smoke = output, smoke
        self.started, self.last = time.perf_counter(), 0.

    def update(self, event, force=False):
        now = time.perf_counter()
        if not force and now-self.last < 5:
            return
        self.last = now
        value = dict(state='running', smoke=self.smoke, elapsed_seconds=now-self.started, **event)
        write_json(self.output/'status.json', value)
        message = (f"{event.get('detail', '')} | {event.get('stage', '')} "
                   f"{event.get('done', 0)}/{event.get('total', 0)} | elapsed {duration(now-self.started)} "
                   f"| stage ETA {duration(event.get('eta_seconds'))}")
        if event.get('training_eta_seconds') is not None:
            message += ' | remaining training~ '+duration(event['training_eta_seconds'])+' (BCH evaluation extra)'
        if event.get('validation'):
            m = event['validation']
            message += f" | val HD={m['genuine_macro_hamming']:.2f}, <=32={m['genuine_macro_within_t']:.2%}"
        print(message, flush=True)
        with (self.output/'progress.log').open('a', encoding='utf-8') as stream:
            stream.write(message+'\n')


def config_for(args, fusion, classes):
    return ModelConfig(fusion, args.projection_hidden, args.projection_dim, args.hash_hidden, classes)


def train_candidate(data, users, plans, banks, args, directory, fusion, weight,
                    seed, pairing, reporter, completed_epochs, total_epochs, training_started):
    torch.manual_seed(seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(seed)
    model = DCCAFusionHash(config_for(args, fusion, len(users))).to(args.device)
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    meta_base = dict(model_config=model.configuration(), fusion=fusion, cca_weight=weight,
                     seed=seed, pairing_seed=pairing, parameters=sum(p.numel() for p in model.parameters()),
                     initial_state_sha256=digest.hexdigest())
    save(directory/'initial.pt', model, meta_base)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best, selected = [], None, None
    started = time.perf_counter()
    loss_names = ('loss', 'hash_loss', 'ce', 'quantization', 'balance', 'cca_loss', 'cca_correlation', 'cca_weighted')
    label = f'{fusion} lambda={weight:g} pairing={pairing} seed={seed}'
    for epoch in range(args.epochs+1):
        totals, steps = {key: 0. for key in loss_names}, 0
        if epoch:
            model.beta.fill_([1., 2., 5., 10.][min(3, (epoch-1)*4//args.epochs)])
            plan = make_plan(data, users, 'train', args.sample_seed, epoch=epoch)
            x = bank(data, plan, args.device)
            batches = list(identity_batches(plan, args.batch_size, args.train_rounds,
                np.random.default_rng(np.random.SeedSequence([seed, epoch, 47]))))
            model.train()
            for step, (uid, qid) in enumerate(batches, 1):
                uid, qid = torch.as_tensor(uid, device=args.device), torch.as_tensor(qid, device=args.device)
                details = model.forward_details(torch.cat((x['ef'][uid], x['qf'][qid])),
                                                torch.cat((x['ep'][uid], x['qp'][qid])))
                loss, parts = objective(model, details, torch.cat((uid, uid)), weight, args.cca_ridge,
                                       args.cca_components, args.quantization_weight, args.balance_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite objective: '+label)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                for name, value in dict(loss=loss, **parts).items():
                    totals[name] += float(value.detach())
                steps += 1
                progress = epoch-1+step/len(batches)
                all_progress = completed_epochs+progress
                reporter.update(dict(stage='training', detail=label, done=round(progress, 3), total=args.epochs,
                    eta_seconds=(time.perf_counter()-started)/progress*(args.epochs-progress),
                    training_eta_seconds=(time.perf_counter()-training_started)/all_progress*(total_epochs-all_progress)))
        metrics = distance_many(model, banks, plans)
        key, reasons = selection(metrics, args)
        meta = dict(**meta_base, epoch=epoch, beta=float(model.beta), guard_passed=not reasons,
                    guard_failures=reasons, validation=metrics, selection_key=list(key))
        if epoch == 0:
            write_json(directory/'initial_metrics.json', meta)
        elif best is None or key > best:
            best, selected = key, meta
            save(directory/'best_recovery.pt', model, meta)
            write_json(directory/'best_recovery.json', meta)
        history.append(dict(epoch=epoch, beta=float(model.beta),
            **{name: totals[name]/steps if steps else None for name in loss_names},
            val_HD=metrics['genuine_macro_hamming'], val_within32=metrics['genuine_macro_within_t'],
            val_impostor_within32=metrics['impostor']['within_t'], val_EER=metrics['eer_discrete'],
            variable_bits=metrics['variable_bits'], guard_passed=not reasons))
        write_csv(directory/'history.csv', list(history[0]), history)
        if epoch % 10 == 0 or epoch == args.epochs:
            global_done = completed_epochs+epoch
            reporter.update(dict(stage='training', detail=label, done=epoch, total=args.epochs, validation=metrics,
                eta_seconds=(time.perf_counter()-started)/epoch*(args.epochs-epoch) if epoch else None,
                training_eta_seconds=(time.perf_counter()-training_started)/global_done*(total_epochs-global_done)
                if global_done else None), True)
    save(directory/'last.pt', model, meta)
    return dict(**selected, checkpoint=str(directory/'best_recovery.pt'),
                initial_sha256=sha256(directory/'initial.pt'))


def select_global_weights(records, weights):
    """Only VALIDATION fields are read; choose one weight per fusion, not per TEST seed."""
    chosen, audit = {}, {}
    for fusion in ('concat', 'gated'):
        options = []
        for weight in weights:
            members = [r for r in records if r['fusion'] == fusion and r['cca_weight'] == weight]
            if not members:
                raise ValueError('Missing validation candidates')
            mean = lambda key: float(np.mean([r['validation'][key] for r in members]))
            passes = sum(r['guard_passed'] for r in members)
            if passes:
                key = (passes, mean('genuine_macro_within_t'), -mean('genuine_macro_hamming'),
                       -mean('eer_discrete'), -weight)
            else:
                key = (0, -float(np.mean([r['validation']['impostor']['within_t'] for r in members])),
                       -mean('eer_discrete'), -mean('genuine_macro_hamming'), -weight)
            options.append(dict(cca_weight=weight, runs=len(members), key=list(key)))
        winner = max(options, key=lambda x: x['key'])
        chosen[fusion], audit[fusion] = winner['cca_weight'], options
    return chosen, audit


def condition_name(fusion, weight):
    return ('B_concat_dcca' if weight else 'A_concat') if fusion == 'concat' else ('D_gated_dcca' if weight else 'C_gated')


def snapshot(output):
    hashes = snapshot_dependencies(output)
    for source in Path(__file__).parent.iterdir():
        if source.is_file() and source.suffix in ('.py', '.md', '.json', '.sh'):
            dest = output/'source'/source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            hashes[str(source)] = sha256(source)
    return hashes


def run(args, data):
    prefix = 'SMOKE_dcca_' if args.smoke else 'dcca_'
    output = args.output_dir/(prefix+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    reporter = Reporter(output, args.smoke)
    try:
        hashes = snapshot(output)
        write_json(output/'config.json', dict(arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
            source_sha256=hashes, input_sha256=data.hashes, python=platform.python_version(), torch=str(torch.__version__),
            numpy=np.__version__, bch_t=32, representation_bits=512, enrollment=3, query=1,
            experiment='DCCA loss ablation; matched architectures; no new BCH radius loss',
            selection='VALIDATION epochs and global lambda/fusion; TEST after all selections',
            same_person_modalities=False, full_FE=False))
        setups, records, completed = {}, [], 0
        weights = [0.]+args.cca_weights
        total_epochs = 2*len(weights)*len(args.seeds)*len(args.pairing_seeds)*args.epochs
        training_started = time.perf_counter()
        for pairing in args.pairing_seeds:
            groups, splits = participants(data, args.split_seed, pairing)
            directory = output/f'pairing{pairing}'
            directory.mkdir()
            write_json(directory/'participants.json', groups)
            write_json(directory/'splits.json', splits)
            plans = {split: [make_plan(data, groups[split], split, args.sample_seed, fold=fold) for fold in range(4)]
                     for split in ('validation', 'test')}
            for split, value in plans.items():
                write_json(directory/(split+'_protocol.json'), value)
            val_banks = [bank(data, p, args.device) for p in plans['validation']]
            setups[pairing] = (groups, plans)
            for seed in args.seeds:
                for fusion in ('concat', 'gated'):
                    for index, weight in enumerate(weights):
                        dest = directory/f'{fusion}_candidate{index}_seed{seed}'
                        dest.mkdir()
                        record = train_candidate(data, groups['train'], plans['validation'], val_banks, args,
                            dest, fusion, weight, seed, pairing, reporter, completed, total_epochs, training_started)
                        records.append(record)
                        completed += args.epochs
                        write_json(output/'validation_candidates.json', records)
        chosen, selection_audit = select_global_weights(records, args.cca_weights)
        for fusion in ('concat', 'gated'):
            for pairing in args.pairing_seeds:
                for seed in args.seeds:
                    starts = {r['initial_state_sha256'] for r in records if
                              (r['fusion'], r['pairing_seed'], r['seed']) == (fusion, pairing, seed)}
                    if len(starts) != 1:
                        raise RuntimeError('DCCA and control initial states differ')
        endpoints = [r for r in records if r['cca_weight'] in (0., chosen[r['fusion']])]
        frozen = {str(Path(r['checkpoint']).relative_to(output)): sha256(r['checkpoint']) for r in endpoints}
        # This is written BEFORE any TEST forward pass, BCH evaluation or correlation audit.
        write_json(output/'selection_complete.json', dict(completed_at=datetime.now().isoformat(),
            selected_weights=chosen, validation_candidates=selection_audit, checkpoints=frozen,
            test_used_for_selection=False, epoch_zero_eligible=False))
        bch = BCHSketch(output/'bch', 32)
        rows, evaluation_started = [], time.perf_counter()
        for i, record in enumerate(endpoints):
            condition = condition_name(record['fusion'], record['cca_weight'])
            groups, plans = setups[record['pairing_seed']]
            model = DCCAFusionHash(ModelConfig(**record['model_config'])).to(args.device)
            selected = restore(record['checkpoint'], model)
            fitted, calibration = fit_train_directions(model, data, groups['train'], args)
            banks = {split: [bank(data, plan, args.device) for plan in plans[split]] for split in plans}
            diag = {split: correlation_audit(model, values, fitted) for split, values in banks.items()}
            dest = output/'evaluation'/f"pairing{record['pairing_seed']}"/f"{condition}_seed{record['seed']}"
            reporter.update(dict(stage='test', detail=f"{condition} pairing={record['pairing_seed']} seed={record['seed']}",
                done=i, total=len(endpoints), eta_seconds=(time.perf_counter()-evaluation_started)/i*(len(endpoints)-i) if i else None), True)
            result = evaluate_many(model, banks['test'], plans['test'], bch, dest, reporter.update)
            write_json(dest/'correlation.json', dict(**diag, calibration=calibration))
            np.savez_compressed(dest/'train_canonical_directions.npz', **{k: v.numpy() for k,v in fitted.items()})
            row = result_row(condition, 'best_recovery', record['seed'], record['pairing_seed'], selected, result)
            row.update(cca_weight=record['cca_weight'], parameters=record['parameters'],
                       test_correlation=diag['test']['matched_mean'], test_shuffled_correlation=diag['test']['shuffled_mean'],
                       validation_correlation=diag['validation']['matched_mean'], ones_fraction=result['distance']['ones_fraction'])
            rows.append(row)
            write_csv(output/'comparison.csv', list(rows[0]), rows)
        data.assert_unchanged()
        if any(sha256(path) != digest for path, digest in hashes.items()):
            raise RuntimeError('Source changed during run; outputs must be reviewed')
        if any(sha256(output/path) != digest for path, digest in frozen.items()):
            raise RuntimeError('Selected checkpoint changed during evaluation')
        if any(not math.isclose(r['genuine_within32'], r['genuine_exact_BCH'], abs_tol=1e-12) for r in rows):
            raise RuntimeError('BCH exact recovery disagrees with t=32 distance on genuine pairs')
        write_report(output, rows, args.smoke, chosen)
        write_json(output/'verification.json', dict(inputs_unchanged=True, sources_unchanged=True,
            checkpoints_unchanged=True, selected_endpoints=len(rows), fits=len(records),
            test_used_for_selection=False, within_fusion_initial_states_identical=True,
            genuine_within32_matches_exact_BCH=True))
        write_json(output/'status.json', dict(state='complete', smoke=args.smoke,
            elapsed_seconds=time.perf_counter()-reporter.started, trained_candidates=len(records), evaluated_endpoints=len(rows)))
        print('COMPLETE: '+str(output/'summary.md'), flush=True)
    except BaseException as error:
        write_json(output/'status.json', dict(state='failed', error=repr(error), elapsed_seconds=time.perf_counter()-reporter.started))
        raise


def main():
    args = parser().parse_args()
    if args.smoke:
        args.epochs, args.train_rounds = 2, 1
        args.seeds, args.pairing_seeds = args.seeds[:1], args.pairing_seeds[:1]
        # Two positive candidates exercise validation-only lambda selection.
        args.cca_weights = args.cca_weights[:2]
    validate(args)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = Data(args.face_cache, args.finger_cache)
    for pairing in args.pairing_seeds:
        groups, _ = participants(data, args.split_seed, pairing)
        for split, users in groups.items():
            for fold in range(4):
                make_plan(data, users, split, args.sample_seed, epoch=1 if split == 'train' else 0, fold=fold)
    sizes = {split: len(users) for split,users in groups.items()}
    if min(sizes.values()) < 2:
        raise ValueError('Insufficient identities for correlation and impostor evaluation')
    fits = 2*(1+len(args.cca_weights))*len(args.seeds)*len(args.pairing_seeds)
    print(f'Device={args.device}; people={sizes}; registration=3, query=1; 512 bits, BCH t=32; '
          f'projection={args.projection_dim}; {fits} fits, {args.epochs} epochs each', flush=True)
    if args.projection_dim >= 2*min(args.batch_size, sizes['train'])-1:
        print('NOTE: projection dimension reaches/exceeds typical centered batch rank; ridge does not create independent samples.', flush=True)
    if args.check_only:
        data.assert_unchanged()
        print('Read-only protocol check passed. No training or result directories created.', flush=True)
        return
    run(args, data)


if __name__ == '__main__':
    main()
