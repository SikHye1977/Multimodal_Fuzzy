"""Run three paper families on Dryad/MUCT with fixed 512-bit BCH t=32."""
import argparse
from datetime import datetime
import json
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
from scripts.common.runtime import sha256, write_json, write_csv
from reproduce_basline.bch import BCHSketch
from reproduce_basline.evaluation import selection
from reproduce_basline.run import Reporter, save, restore
from .data import Data, participants, make_plan, bank, identity_batches
from .models import METHODS, NEURAL, FITTED, FIXED, build, mdh_loss, fit_pca
from .evaluation import distance_many, evaluate_many
from .prepare import DEFAULT_CACHE


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--face-cache', type=Path, default=ROOT/'feature_extractors/results/full_dataset_check/face_embeddings.npz')
    p.add_argument('--finger-cache', type=Path, default=DEFAULT_CACHE/'fingerprint_embeddings.npz')
    p.add_argument('--output-dir', type=Path, default=ROOT/'reproduce_basline/results')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--seeds', type=int, nargs='+', default=[17, 29, 43])
    p.add_argument('--pairing-seeds', type=int, nargs='+', default=[17, 29, 43])
    p.add_argument('--split-seed', type=int, default=2026)
    p.add_argument('--sample-seed', type=int, default=2026)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--train-rounds', type=int, default=4)
    p.add_argument('--itq-iterations', type=int, default=50)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--quantization-weight', type=float, default=.01)
    p.add_argument('--balance-weight', type=float, default=.01)
    p.add_argument('--max-far', type=float, default=.001)
    p.add_argument('--min-impostor-mean', type=float, default=96.)
    p.add_argument('--min-variable-bits', type=int, default=256)
    p.add_argument('--max-constant-probe', type=float, default=.01)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--smoke', action='store_true')
    return p


def validate(args):
    for key in ('epochs', 'train_rounds', 'itq_iterations', 'threads'):
        if getattr(args, key) < 1:
            raise ValueError(key)
    if args.batch_size < 2 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('Invalid learning rate / batch size')
    for key in ('weight_decay', 'quantization_weight', 'balance_weight'):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) < 0:
            raise ValueError(key)
    for key in ('max_far', 'max_constant_probe'):
        if not 0 <= getattr(args, key) <= 1:
            raise ValueError(key)
    if not 0 <= args.min_variable_bits <= 512 or not 0 <= args.min_impostor_mean <= 512:
        raise ValueError('Invalid guards')
    for values in (args.seeds, args.pairing_seeds, args.methods):
        if not values or len(set(values)) != len(values):
            raise ValueError('Empty or duplicated selections')
    if min(args.seeds+args.pairing_seeds+[args.split_seed, args.sample_seed]) < 0:
        raise ValueError('Negative seed')
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu. No environment changes are made.')


def snapshot(output):
    sources = list(Path(__file__).parent.glob('*.py')) + list(Path(__file__).parent.glob('*.md'))
    sources += list(Path(__file__).parent.glob('*.json')) + list(Path(__file__).parent.glob('*.sh'))
    sources += list((ROOT/'reproduce_basline').glob('*.py')) + list((ROOT/'reproduce_basline').glob('*.cpp'))
    sources += [ROOT/'BCH'/name for name in ('BCH.cpp', 'BCH.hpp')]
    sources += [ROOT/'scripts/common'/name for name in ('data.py', 'runtime.py', 'paths.py')]
    sources += [ROOT/'feature_extractors/run.sh', ROOT/'feature_extractors/deepprint_flx/extractor.py']
    hashes = {}
    for source in sources:
        dest = output/'source'/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        hashes[str(source)] = sha256(source)
    return hashes


def keys(metrics, args):
    recovery, reasons = selection(metrics, args)
    return dict(best_recovery=recovery,
                best_eer=(int(not reasons), -metrics['eer_discrete'], -metrics['genuine_macro_hamming'])), reasons


def train(model, data, users, plans, banks, args, directory, seed, pairing, reporter, remaining):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best, started = [], {}, time.perf_counter()
    for epoch in range(args.epochs+1):
        totals, steps = {}, 0
        if epoch:
            model.beta.fill_([1., 2., 5., 10.][min(3, (epoch-1)*4//args.epochs)])
            plan = make_plan(data, users, 'train', args.sample_seed, epoch=epoch)
            x = bank(data, plan, args.device)
            batches = list(identity_batches(plan, args.batch_size, args.train_rounds,
                np.random.default_rng(np.random.SeedSequence([seed, epoch, 47]))))
            model.train()
            for step, (uid, qid) in enumerate(batches, 1):
                uid = torch.as_tensor(uid, device=args.device)
                qid = torch.as_tensor(qid, device=args.device)
                raw = model(torch.cat((x['ef'][uid], x['qf'][qid])), torch.cat((x['ep'][uid], x['qp'][qid])))
                loss, parts = mdh_loss(model, raw, torch.cat((uid, uid)), args.quantization_weight, args.balance_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite objective')
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                for name, value in dict(loss=loss, **parts).items():
                    totals[name] = totals.get(name, 0.)+float(value.detach())
                steps += 1
                done = epoch-1+step/len(batches)
                rate = (time.perf_counter()-started)/done
                reporter.update(dict(stage='training', detail=f'{model.method} pairing={pairing} seed={seed}',
                    done=round(done, 2), total=args.epochs, eta_seconds=rate*(args.epochs-done),
                    training_eta_seconds=rate*(args.epochs-done+remaining)))
        metrics = distance_many(model, banks, plans)
        choices, reasons = keys(metrics, args)
        meta = dict(method=model.method, seed=seed, pairing_seed=pairing, epoch=epoch,
                    beta=float(model.beta), guard_passed=not reasons, guard_failures=reasons, validation=metrics)
        if epoch == 0:
            save(directory/'initial.pt', model, meta)
        else:
            for endpoint, choice in choices.items():
                if endpoint not in best or choice > best[endpoint]:
                    best[endpoint] = choice
                    selected = dict(meta, endpoint=endpoint, selection_key=list(choice))
                    save(directory/(endpoint+'.pt'), model, selected)
                    write_json(directory/(endpoint+'.json'), selected)
        history.append(dict(epoch=epoch, beta=float(model.beta),
            **{k: totals[k]/steps if steps else None for k in ('loss', 'ce', 'quantization', 'balance')},
            val_HD=metrics['genuine_macro_hamming'], val_within32=metrics['genuine_macro_within_t'],
            val_impostor_within32=metrics['impostor']['within_t'], val_EER=metrics['eer_discrete'],
            variable_bits=metrics['variable_bits'], guard_passed=not reasons))
        write_csv(directory/'history.csv', list(history[0]), history)
        if epoch % 10 == 0 or epoch == args.epochs:
            rate = (time.perf_counter()-started)/epoch if epoch else None
            reporter.update(dict(stage='training', detail=f'{model.method} pairing={pairing} seed={seed}',
                done=epoch, total=args.epochs, eta_seconds=rate*(args.epochs-epoch) if rate else None,
                training_eta_seconds=rate*(args.epochs-epoch+remaining) if rate else None, validation=metrics), True)
    save(directory/'last.pt', model, meta)
    return [(model.method, name, seed, pairing, directory/(name+'.pt')) for name in ('best_recovery', 'best_eer')]


def calibration_pool(data, users, args):
    # Eight independently sampled enrollment/query configurations, TRAIN only.
    # Two vectors/person/round; equal person and enrollment/query mass.
    samples, details = [], []
    for epoch in range(1, 9):
        plan = make_plan(data, users, 'train', args.sample_seed, epoch)
        x = bank(data, plan, 'cpu')
        rng = np.random.default_rng(np.random.SeedSequence([args.sample_seed, epoch, 941]))
        labels = np.asarray(plan['labels'])
        qid = np.asarray([rng.choice(np.flatnonzero(labels == i)) for i in range(len(users))])
        samples += [torch.cat((x['ef'], x['ep']), 1), torch.cat((x['qf'][qid], x['qp'][qid]), 1)]
        details.append(dict(plan=plan, selected_query_rows=qid.tolist()))
    return torch.cat(samples), details


def result_row(method, endpoint, seed, pairing, selected, result):
    d, b = result['distance'], result['bch']
    return dict(method=method, endpoint=endpoint, seed=seed, pairing_seed=pairing,
        selected_epoch=selected.get('epoch'), guard_passed=selected['guard_passed'],
        genuine_count=d['genuine']['count'], real_test_people=d['real_people'],
        genuine_HD=d['genuine']['mean'], genuine_p95=d['genuine']['p95'],
        genuine_within32=d['genuine_macro_within_t'], genuine_exact_BCH=b['genuine']['exact_recovery'],
        genuine_wrong_candidate=b['genuine']['wrong_candidate'],
        genuine_CI_low=result['genuine_person_bootstrap_95ci'][0], genuine_CI_high=result['genuine_person_bootstrap_95ci'][1],
        impostor_count=b['impostor']['count'], impostor_HD=d['impostor']['mean'],
        impostor_within32=d['impostor']['within_t'], impostor_exact_BCH=b['impostor']['exact_recovery'],
        replaced_face_BCH=result['all_swaps']['replaced_face']['exact_recovery'],
        replaced_finger_BCH=result['all_swaps']['replaced_finger']['exact_recovery'],
        constant_probe_BCH=b['constant_probe_exact_recovery'], EER=d['eer_discrete'], variable_bits=d['variable_bits'])


def aggregate(rows, by_pairing=False):
    group_keys = ('method', 'endpoint', 'pairing_seed') if by_pairing else ('method', 'endpoint')
    output = []
    for group in sorted({tuple(row[k] for k in group_keys) for row in rows}):
        members = [row for row in rows if tuple(row[k] for k in group_keys) == group]
        item = dict(zip(group_keys, group), runs=len(members))
        for metric in rows[0]:
            if metric in (*group_keys, 'seed', 'pairing_seed'):
                continue
            values = [float(row[metric]) for row in members if row[metric] is not None]
            item[metric+'_mean'] = float(np.mean(values)) if values else None
            item[metric+'_std'] = float(np.std(values)) if values else None
        output.append(item)
    return output


def report(output, rows, smoke):
    summary = aggregate(rows)
    write_csv(output/'aggregate.csv', list(summary[0]), summary)
    by_pairing = aggregate(rows, True)
    write_csv(output/'aggregate_by_pairing.csv', list(by_pairing[0]), by_pairing)
    lines = ['# MUCT + Dryad: three paper families, BCH t=32', '',
        'SMOKE ONLY; not a performance experiment.' if smoke else 'Exploratory experiment. Mean ± population SD across listed training/pairing runs.', '',
        'Primary checkpoint: best_recovery selected only on validation with guards. best_eer is secondary.',
        'MDH is the representation portion of MDHND, with the original NND replaced by the common syndrome BCH.',
        'GMU + MDH head and PCA-ITQ are adaptations, not original biometric system replications.', '',
        '| Method | Endpoint | Runs | Genuine HD | P95 HD | Within32 | Exact BCH | Impostor BCH | Face swapped | Finger swapped | Guard pass |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        def fmt(key, percent=False):
            scale = 100 if percent else 1
            return f"{scale*r[key+'_mean']:.2f} ± {scale*r[key+'_std']:.2f}"+('%' if percent else '')
        lines.append(f"| {r['method']} | {r['endpoint']} | {r['runs']} | {fmt('genuine_HD')} | {fmt('genuine_p95')} | "
            f"{fmt('genuine_within32', True)} | {fmt('genuine_exact_BCH', True)} | {fmt('impostor_exact_BCH', True)} | "
            f"{fmt('replaced_face_BCH', True)} | {fmt('replaced_finger_BCH', True)} | {r['guard_passed_mean']:.2f} |")
    lines += ['', '149 virtual people: 89 train / 30 validation / 30 test. One right index finger per Dryad person.',
        'Dryad participant6 has only two pixel-distinct captures among four files; excluded before the completed run.',
        '3 enrollment images averaged, 1 query image per modality. Four capture rotations: 120 genuine attempts, 3480 impostor pairs per run.',
        'The four rotations and repeated seeds are correlated. Seed SD is not a population confidence interval.',
        'The original source face cache has 276 people; only 149 assigned people are used in this protocol.',
        'MUCT has been used in past project experiments; this is not a wholly untouched external validation.',
        'Partial swaps are all alternatives within the test set. These are empirical attacks, not a public-helper security proof.',
        'Guard failure marks a diagnostic result; low error alone does not qualify a system.',
        '512-bit exact representation recovery is measured, not a completed FE/key extractor or 512-bit secrecy.']
    (output/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run(args, data):
    output = args.output_dir/(('SMOKE_dryad_' if args.smoke else 'dryad_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    reporter = Reporter(output, args.smoke)
    print(f'OUTPUT={output}', flush=True)
    try:
        source_hashes = snapshot(output)
        write_json(output/'config.json', dict(arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
            source_sha256=source_hashes, input_sha256=data.hashes, python=platform.python_version(), torch=str(torch.__version__),
            enrollment=3, query=1, representation_bits=512, bch_t=32, virtual_pairing=True, full_FE=False,
            exact_paper_replication=False, neural_decoder_included=False, helper_storage_bits=640,
            selected_finger='right index (Dryad finger 2)', selection_primary='validation best_recovery with guards',
            excluded_duplicate_fingerprint_people=sorted(data.excluded_people, key=int)))
        for path in (args.finger_cache.parent/'report.json', args.finger_cache.parent/'source.json',
                     args.finger_cache.parent/'duplicate_audit.json',
                     args.face_cache.parent/'report.json'):
            if path.exists():
                shutil.copyfile(path, output/(('finger_' if path.parent == args.finger_cache.parent else 'face_')+path.name))
        setups, endpoints = {}, []
        total_epochs = len(args.pairing_seeds)*len(args.seeds)*sum(m in NEURAL for m in args.methods)*args.epochs
        completed_epochs = 0
        for pairing in args.pairing_seeds:
            groups, splits = participants(data, args.split_seed, pairing)
            directory = output/f'pairing{pairing}'; directory.mkdir()
            write_json(directory/'participants.json', groups); write_json(directory/'splits.json', splits)
            plans = {split: [make_plan(data, groups[split], split, args.sample_seed, fold=fold) for fold in range(4)]
                     for split in ('validation', 'test')}
            for split, records in plans.items():
                write_json(directory/(split+'_protocol.json'), records)
            val_banks = [bank(data, plan, args.device) for plan in plans['validation']]
            setups[pairing] = (groups, plans)
            for seed in args.seeds:
                for method in args.methods:
                    if method not in NEURAL:
                        continue
                    torch.manual_seed(seed)
                    model = build(method, len(groups['train']), seed).to(args.device)
                    dest = directory/f'{method}_seed{seed}'; dest.mkdir()
                    write_json(dest/'parameters.json', dict(total=sum(p.numel() for p in model.parameters()),
                        note='Equal epochs, data and applicable loss; parameter counts are reported, not equalized.'))
                    endpoints += train(model, data, groups['train'], plans['validation'], val_banks, args,
                        dest, seed, pairing, reporter, total_epochs-completed_epochs-args.epochs)
                    completed_epochs += args.epochs
                    del model
            if any(m in FITTED for m in args.methods):
                pool, pool_details = calibration_pool(data, groups['train'], args)
                write_json(directory/'pca_training_pool.json', pool_details)
                reporter.update(dict(stage='PCA', detail=f'pairing={pairing}, TRAIN only, rows={len(pool)}', done=0, total=1), True)
                mean, projection, retained = fit_pca(pool)
                write_json(directory/'pca_fit.json', dict(samples=len(pool), retained_variance=retained, fit_split='train'))
                for method in args.methods:
                    if method not in FITTED:
                        continue
                    for seed in (args.seeds if method == 'itq' else [-1]):
                        model = build(method, len(groups['train']), seed)
                        model.set_pca(mean, projection)
                        dest = directory/f'{method}_seed{seed}'; dest.mkdir()
                        if method == 'itq':
                            started = time.perf_counter()
                            def callback(step, total, error):
                                reporter.update(dict(stage='ITQ', detail=f'pairing={pairing},seed={seed}, objective={error:.5f}',
                                    done=step, total=total, eta_seconds=(time.perf_counter()-started)/step*(total-step) if step else None), step == total)
                            history = model.fit_itq(pool, args.itq_iterations, seed, callback)
                            write_csv(dest/'history.csv', list(history[0]), history)
                        metrics = distance_many(model.to(args.device), val_banks, plans['validation'])
                        _, reasons = keys(metrics, args)
                        meta = dict(epoch=None, guard_passed=not reasons, guard_failures=reasons, validation=metrics, fit_split='train')
                        save(dest/'fitted.pt', model, meta)
                        endpoints.append((method, 'fitted', seed, pairing, dest/'fitted.pt'))
            for method in args.methods:
                if method in FIXED:
                    model = build(method, 90, -1).to(args.device)
                    metrics = distance_many(model, val_banks, plans['validation'])
                    _, reasons = keys(metrics, args)
                    dest = directory/f'{method}_fixed'; dest.mkdir()
                    save(dest/'fixed.pt', model, dict(epoch=None, guard_passed=not reasons, guard_failures=reasons, validation=metrics))
                    endpoints.append((method, 'fixed', -1, pairing, dest/'fixed.pt'))
        # Freeze ALL choices across all mappings/seeds before ever evaluating TEST.
        write_json(output/'selection_complete.json', dict(completed_at=datetime.now().isoformat(),
            checkpoints={str(path.relative_to(output)): sha256(path) for _,_,_,_,path in endpoints},
            primary_endpoint='best_recovery', secondary_endpoint='best_eer', test_used_for_selection=False))
        bch = BCHSketch(output/'bch', 32)
        rows = []
        for i, (method, endpoint, seed, pairing, path) in enumerate(endpoints):
            groups, plans = setups[pairing]
            model = build(method, len(groups['train']), seed).to(args.device)
            selected = restore(path, model)
            test_banks = [bank(data, plan, args.device) for plan in plans['test']]
            reporter.update(dict(stage='test', detail=f'{method}/{endpoint}, pairing={pairing}, seed={seed}',
                                 done=i, total=len(endpoints)), True)
            result = evaluate_many(model, test_banks, plans['test'], bch,
                output/'evaluation'/f'pairing{pairing}'/f'{method}_{endpoint}_seed{seed}', reporter.update)
            rows.append(result_row(method, endpoint, seed, pairing, selected, result))
            write_csv(output/'comparison.csv', list(rows[0]), rows)
            del model
        data.assert_unchanged()
        report(output, rows, args.smoke)
        write_json(output/'status.json', dict(state='complete', smoke=args.smoke,
            elapsed_seconds=time.perf_counter()-reporter.started, evaluated_endpoints=len(rows)))
        print(f'COMPLETE: {output}/summary.md', flush=True)
    except BaseException as error:
        write_json(output/'status.json', dict(state='failed', error=repr(error),
            elapsed_seconds=time.perf_counter()-reporter.started))
        raise


def main():
    args = parser().parse_args()
    if args.smoke:
        args.epochs = 2; args.train_rounds = 1; args.itq_iterations = 2
        args.pairing_seeds = [args.pairing_seeds[0]]; args.seeds = [args.seeds[0]]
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
    print(f'Device={args.device}; virtual people by split={sizes}; 3+1; 512 bits; BCH t=32; methods={args.methods}', flush=True)
    if args.check_only:
        print('Read-only protocol check passed. No training or results created.', flush=True)
        return
    run(args, data)


if __name__ == '__main__':
    main()
