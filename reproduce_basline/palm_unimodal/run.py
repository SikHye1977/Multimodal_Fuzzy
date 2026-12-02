"""Train unimodal hashing controls; reuse the locked palm DCCA comparison."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from scripts.common.paths import ROOT
from scripts.common.runtime import sha256, write_csv, write_json
from scripts.palm_tau0.data import enrollment_plan
from reproduce_basline.models import mdh_loss
from reproduce_basline.protocol import identity_batches
from reproduce_basline.evaluation import selection
from reproduce_basline.run import save, restore
from reproduce_basline.bch import BCHSketch
from reproduce_basline.dcca_fusion.run import Reporter
from reproduce_basline.palm_dcca.protocol import Data, bank
from .models import CONDITIONS, build, input_from_bank, state_digest, parameter_counts
from .reference import Reference
from .evaluation import validation_metrics, evaluate
from .reporting import paired_comparisons, write_report


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--reference-run', type=Path, default=ROOT/'reproduce_basline/results/palm_dcca_20261130_172042_663419')
    p.add_argument('--source-run', type=Path, default=None, help='Default: identical frozen caches used by reference')
    p.add_argument('--output-dir', type=Path, default=ROOT/'reproduce_basline/results')
    p.add_argument('--conditions', nargs='+', choices=list(CONDITIONS), default=list(CONDITIONS))
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--check-only', action='store_true')
    return p


def configure(args, reference):
    if args.threads < 1 or args.bootstrap < 1 or len(args.conditions) != len(set(args.conditions)):
        raise ValueError('Invalid threads, bootstrap count, or duplicate conditions')
    original = reference.config['arguments']
    # No accidental longer training, different seed set, optimizer or guards.
    for key in ('epochs', 'seeds', 'batch_size', 'train_rounds', 'lr',
                'max_far', 'min_impostor_mean', 'min_variable_bits', 'max_constant_probe'):
        setattr(args, key, original[key])
    if args.source_run is None:
        args.source_run = Path(original['source_run'])
    args.source_run = args.source_run.resolve()
    args.reference_run = args.reference_run.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.smoke:
        args.epochs, args.train_rounds, args.seeds = 2, 1, args.seeds[:1]
        args.bootstrap = min(args.bootstrap, 20)


def train(data, reference, args, directory, condition, seed, classes, reporter, completed, total, start):
    torch.manual_seed(seed)
    model = build(condition, classes)
    _, kind = CONDITIONS[condition]
    initial = state_digest(model.core if kind != 'single' else model)
    if kind != 'single' and initial != reference.initial_digest(kind, seed):
        raise AssertionError('Capacity control does not match the reference initial state')
    base = dict(condition=condition, seed=seed, classes=classes, kind=kind,
                initial_state_sha256=initial, **parameter_counts(model))
    save(directory/'initial.pt', model, base)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    val = bank(data, data.plans['val'])
    best, selected, history = None, None, []
    for epoch in range(args.epochs+1):
        losses = []
        if epoch:
            model.train()
            model.beta.fill_([1.,2.,5.,10.][min(3, (epoch-1)*4//args.epochs)])
            plan = enrollment_plan(data.rows, data.split['train'], seed=2000+epoch)
            x = bank(data, plan)
            enrolled, query = input_from_bank(x,condition,'e'), input_from_bank(x,condition,'q')
            batches = identity_batches(plan, args.batch_size, args.train_rounds,
                np.random.default_rng(np.random.SeedSequence([seed,epoch,47])))
            for uid, qid in batches:
                uid, qid = torch.as_tensor(uid), torch.as_tensor(qid)
                raw = model(torch.cat((enrolled[uid], query[qid])))
                loss, parts = mdh_loss(model, raw, torch.cat((uid,uid)), .01, .01)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{condition} seed {seed} epoch {epoch}')
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                losses.append({k:float(v.detach()) for k,v in dict(loss=loss,**parts).items()})
        value = validation_metrics(model, val, condition, data.plans['val'])
        key, reasons = selection(value, args)
        meta = dict(**base, epoch=epoch, beta=float(model.beta), validation=value,
                    validation_guard_passed=not reasons, guard_failures=reasons, selection_key=list(key))
        if epoch == 0:
            write_json(directory/'epoch0_diagnostic.json', meta)
        elif best is None or key > best:
            best, selected = key, meta
            save(directory/'best.pt', model, meta)
            write_json(directory/'best.json', meta)
        history.append(dict(epoch=epoch, beta=float(model.beta),
            **{k:float(np.mean([v[k] for v in losses])) if losses else None
               for k in ('loss','ce','quantization','balance')},
            validation_hd=value['genuine']['mean'], validation_within32=value['genuine']['within_t'],
            validation_far=value['impostor']['within_t'], guard_passed=not reasons))
        if epoch % 10 == 0 or epoch == args.epochs:
            write_csv(directory/'history.csv', list(history[0]), history)
            done = completed+epoch
            reporter.update(dict(stage='training', detail=f'{condition} seed={seed}', done=done, total=total,
                validation=value, eta_seconds=(time.perf_counter()-start)/done*(total-done) if done else None), True)
    return dict(**selected, checkpoint=str(directory/'best.pt'))


def snapshot(output, reference):
    files = set(Path(p) for p in reference.config['source_hashes'])
    files.update(Path(__file__).parent.glob('*.py'))
    files.update(Path(__file__).parent.glob('*.md'))
    files.add(ROOT/'feature_extractors/run.sh')
    hashes = {}
    for source in sorted(files):
        dest = output/'source'/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, dest)
        hashes[str(source)] = sha256(source)
    return hashes


def run(args, data, reference, classes):
    output = args.output_dir/(('SMOKE_' if args.smoke else '')+'palm_unimodal_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    print('OUTPUT:', output, flush=True)
    reporter = Reporter(output, args.smoke); start = time.perf_counter()
    try:
        hashes = snapshot(output, reference)
        write_json(output/'config.json', dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            source_hashes=hashes, frozen_input_hashes=data.hashes, reference_hashes=reference.hashes,
            n=512, t=32, threshold=0, device='cpu', torch=str(torch.__version__), numpy=np.__version__,
            person_split=data.split, optimizer=dict(name='Adam',lr=args.lr,weight_decay=1e-5,clip_norm=5),
            loss=dict(classification='MDH CE',quantization_weight=.01,balance_weight=.01,cca_weight=0),
            test_used_for_checkpoint_selection=False, reference_test_already_observed=True))
        write_json(output/'plans.json', data.plans)
        records = []; total = len(args.conditions)*len(args.seeds)*args.epochs
        for seed in args.seeds:
            for condition in args.conditions:
                directory = output/'training'/f'{condition}_seed{seed}'; directory.mkdir(parents=True)
                records.append(train(data,reference,args,directory,condition,seed,classes,reporter,
                    len(records)*args.epochs,total,start))
                write_json(output/'validation_selected.json',records)
        # PP and PV versions of each architecture have identical initialization.
        for seed in args.seeds:
            for kind in ('single','concat','gated'):
                starts = {r['initial_state_sha256'] for r in records if r['seed']==seed and r['kind']==kind}
                if len(starts)>1:
                    raise AssertionError('Modality controls started from unequal initial states')
        frozen = {r['checkpoint']:sha256(r['checkpoint']) for r in records}
        write_json(output/'selection_complete.json',dict(new_checkpoints=frozen,
            reference_checkpoints=reference.lock['checkpoints'],epoch_zero_eligible=False,
            test_used_for_selection=False,locked_at=datetime.now().isoformat()))
        # No TEST model inference before the checkpoint lock above.
        bch = BCHSketch(output/'bch',32); rows = []
        for i,r in enumerate(records):
            model = build(r['condition'],classes); restore(r['checkpoint'],model)
            reporter.update(dict(stage='evaluation',detail=f"{r['condition']} seed={r['seed']}",done=i,total=len(records)),True)
            result = evaluate(model,data,r['condition'],bch,output/'evaluation'/f"{r['condition']}_seed{r['seed']}",reporter)
            rows.append(dict(condition=r['condition'],seed=r['seed'],epoch=r['epoch'],origin='new_unimodal',
                cca_weight=0.,validation_guard_passed=r['validation_guard_passed'],
                training_parameters=r['training_parameters'],inference_parameters=r['inference_parameters'],**result))
            write_json(output/'unimodal_results.json',rows)
        if not args.smoke:
            rows += reference.comparison_rows()
        paired = paired_comparisons(rows,data.plans['test'],args.bootstrap)
        if not all(np.isclose(r['genuine_within32'],r['genuine_exact_BCH']) for r in rows):
            raise AssertionError('BCH genuine reconstruction disagrees with within-radius metric')
        if not data.unchanged() or not reference.unchanged():
            raise RuntimeError('Inputs or reference results changed during the run')
        if not all(sha256(p)==h for p,h in hashes.items()) or not all(sha256(p)==h for p,h in frozen.items()):
            raise RuntimeError('Source or selected checkpoints changed during the run')
        elapsed = time.perf_counter()-start
        write_report(output,rows,paired,args,elapsed)
        write_json(output/'status.json',dict(state='complete',smoke=args.smoke,elapsed_seconds=elapsed,
            trained_models=len(records),reference_models=0 if args.smoke else len(reference.rows),
            inputs_unchanged=True,reference_unchanged=True,sources_unchanged=True,
            test_used_for_selection=False,checkpoints_unchanged=True))
        print('COMPLETE:',output/'REPORT.md',flush=True)
    except BaseException as error:
        write_json(output/'status.json',dict(state='failed',error=repr(error),elapsed_seconds=time.perf_counter()-start))
        raise


def main():
    args = parser().parse_args()
    reference = Reference(args.reference_run)
    configure(args,reference)
    torch.set_num_threads(args.threads); torch.use_deterministic_algorithms(True)
    data = Data(args.source_run); classes = reference.validate_data(data)
    print(f'CPU | {len(args.conditions)} conditions x {len(args.seeds)} seeds x {args.epochs} epochs | '
          f'classes={classes}; 512 bits; BCH t=32; enrollment=5, query=1',flush=True)
    if args.check_only:
        for condition in args.conditions:
            print(condition,parameter_counts(build(condition,classes)),flush=True)
        print('Frozen inputs, person split, plans and reference checks passed; no training/output created.'); return
    run(args,data,reference,classes)


if __name__ == '__main__':
    main()
