"""Run literature-derived encoders under the existing paired-palm BCH protocol."""
import argparse
import copy
from datetime import datetime
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from scripts.common.paths import ROOT
from scripts.common.runtime import sha256,write_csv,write_json
from reproduce_basline.models import fit_pca
from reproduce_basline.evaluation import selection
from reproduce_basline.run import save,restore
from reproduce_basline.bch import BCHSketch
from reproduce_basline.dcca_fusion.run import Reporter
from reproduce_basline.palm_dcca.protocol import Data,bank,metrics
from reproduce_basline.palm_unimodal.reference import Reference,read
from reproduce_basline.palm_dcca_controls.run import verify_training_source
from .learning import NEURAL,METHODS,build,sizes,train,calibration_pool
from .evaluation import evaluate
from .reporting import paired_comparisons,report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run',type=Path,default=ROOT/'reproduce_basline/results/palm_dcca_20261130_172042_663419')
    p.add_argument('--source-run',type=Path)
    p.add_argument('--output-dir',type=Path,default=ROOT/'reproduce_basline/results')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--smoke',action='store_true')
    return p


def configure(args,reference):
    if args.threads<1 or args.bootstrap<1 or len(set(args.methods))!=len(args.methods):
        raise ValueError('Invalid threads/bootstrap/methods')
    original = reference.config['arguments']
    for key in ('epochs','seeds','batch_size','train_rounds','lr','max_far','min_impostor_mean','min_variable_bits','max_constant_probe'):
        setattr(args,key,copy.deepcopy(original[key]))
    args.itq_iterations = 50
    if args.source_run is None:
        args.source_run = Path(original['source_run'])
    for key in ('reference_run','source_run','output_dir'):
        setattr(args,key,getattr(args,key).resolve())
    if args.smoke:
        args.epochs,args.train_rounds,args.seeds,args.itq_iterations = 2,1,args.seeds[:1],2
        args.bootstrap = min(args.bootstrap,20)


def snapshot(output,reference):
    paths = set(Path(p) for p in reference.config['source_hashes'])
    for folder in ('palm_baselines','palm_unimodal','palm_dcca_controls'):
        paths.update((ROOT/'reproduce_basline'/folder).glob('*.py'))
        paths.update((ROOT/'reproduce_basline'/folder).glob('*.md'))
    paths.update(ROOT/p for p in ('feature_extractors/run.sh','scripts/common/paths.py','reproduce_basline/SOURCES.json'))
    hashes = {}
    for source in sorted(paths):
        target = output/'source'/source.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        hashes[str(source)] = sha256(source)
    return hashes


def run(args,data,reference,classes):
    output = args.output_dir/(('SMOKE_' if args.smoke else '')+'palm_baselines_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    print('OUTPUT:',output,flush=True)
    reporter = Reporter(output,args.smoke)
    start = time.perf_counter()
    try:
        hashes = snapshot(output,reference)
        write_json(output/'config.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            source_hashes=hashes,frozen_input_hashes=data.hashes,reference_hashes=reference.hashes,
            person_split=data.split,n=512,t=32,threshold=0,device='cpu',torch=str(torch.__version__),numpy=np.__version__,
            original_paper_replication=False,full_FE=False,extractors_frozen=True,
            test_used_for_selection=False,reference_test_already_observed=True,
            optimizer=dict(name='Adam',lr=args.lr,weight_decay=1e-5,clip_norm=5),
            loss=dict(quantization_weight=.01,balance_weight=.01,cca_weight=0),
            unequal_model_capacity=True,baseline_hyperparameter_sweep=False))
        write_json(output/'plans.json',data.plans)
        records = []
        total = sum(m in NEURAL for m in args.methods)*len(args.seeds)*args.epochs
        for seed in args.seeds:
            for method in args.methods:
                if method not in NEURAL:
                    continue
                directory = output/'training'/f'{method}_seed{seed}'
                directory.mkdir(parents=True)
                records.append(train(data,args,directory,method,seed,classes,reporter,len(records)*args.epochs,total,start))
                write_json(output/'validation_selected.json',records)
        neural_count = len(records)
        if any(m not in NEURAL for m in args.methods):
            pool,details = calibration_pool(data)
            write_json(output/'pca_training_pool.json',dict(rows=len(pool),plans=details,fit_split='train'))
            reporter.update(dict(stage='PCA',detail=f'TRAIN only, rows={len(pool)}',done=0,total=1),True)
            mean,projection,retained = fit_pca(pool)
            write_json(output/'pca_fit.json',dict(rows=len(pool),retained_variance=retained,fit_split='train'))
            for method in args.methods:
                if method in NEURAL:
                    continue
                for seed in args.seeds if method=='itq' else args.seeds[:1]:
                    directory = output/'training'/f'{method}_seed{seed}'
                    directory.mkdir(parents=True)
                    model = build(method,classes,seed)
                    model.set_pca(mean,projection)
                    if method=='itq':
                        started = time.perf_counter()
                        def callback(step,steps,error):
                            reporter.update(dict(stage='ITQ',detail=f'seed={seed}, quantization={error:.5f}',done=step,total=steps,
                                eta_seconds=(time.perf_counter()-started)/step*(steps-step) if step else None))
                        history = model.fit_itq(pool,args.itq_iterations,seed,callback)
                        write_csv(directory/'history.csv',list(history[0]),history)
                    value = metrics(model,bank(data,data.plans['val']),data.plans['val'])
                    _,reasons = selection(value,args)
                    meta = dict(condition=method,seed=seed,epoch=None,iteration=args.itq_iterations if method=='itq' else None,
                        selection='predefined_final_train_fit',validation=value,validation_guard_passed=not reasons,
                        guard_failures=reasons,**sizes(model))
                    save(directory/'best.pt',model,meta)
                    write_json(directory/'best.json',meta)
                    records.append(dict(**meta,checkpoint=str(directory/'best.pt')))
                    write_json(output/'validation_selected.json',records)
        frozen = {r['checkpoint']:sha256(r['checkpoint']) for r in records}
        write_json(output/'selection_complete.json',dict(new_checkpoints=frozen,endpoints=records,
            reference_checkpoints=reference.lock['checkpoints'],test_used_for_selection=False,epoch_zero_eligible=False,
            locked_at=datetime.now().isoformat()))
        # No TEST inference before all trained/fitted endpoints are fixed.
        bch = BCHSketch(output/'bch',32)
        rows = []
        evaluation_start = time.perf_counter()
        for i,r in enumerate(records):
            model = build(r['condition'],classes,r['seed'])
            restore(r['checkpoint'],model)
            name = f"{r['condition']}_seed{r['seed']}"
            result = evaluate(model,data,bch,output/'evaluation'/name,reporter)
            rows.append(dict(condition=r['condition'],seed=r['seed'],epoch=r['epoch'],origin='new_external_baseline',
                validation_guard_passed=r['validation_guard_passed'],**sizes(model),**result))
            write_json(output/'baseline_results.json',rows)
            reporter.update(dict(stage='evaluation',detail=name,done=i+1,total=len(records),
                eta_seconds=(time.perf_counter()-evaluation_start)/(i+1)*(len(records)-i-1)),True)
        if not args.smoke:
            for row in reference.comparison_rows():
                if row['condition'] not in ('A_concat','B_concat_dcca'):
                    continue
                probes = read(Path(row['evaluation_dir'])/'metrics.json')['modality_probes']
                rows.append(dict(row,stored_linear_coefficients=0,
                    **{k:probes[k]['exact_recovery'] for k in ('replace_palmprint','replace_palmvein')}))
        paired = paired_comparisons(rows,data.plans['test'],args.bootstrap)
        if not data.unchanged() or not reference.unchanged():
            raise RuntimeError('Input/reference results changed')
        if not all(sha256(p)==h for p,h in hashes.items()) or not all(sha256(p)==h for p,h in frozen.items()):
            raise RuntimeError('Source/checkpoints changed')
        elapsed = time.perf_counter()-start
        report(output,rows,paired,args,elapsed)
        write_json(output/'status.json',dict(state='complete',smoke=args.smoke,elapsed_seconds=elapsed,
            neural_models=neural_count,fitted_models=len(records)-neural_count,
            evaluated_new_models=len(records),reference_models=len(rows)-len(records),
            test_used_for_selection=False,inputs_unchanged=True,reference_unchanged=True,
            sources_unchanged=True,checkpoints_unchanged=True))
        print('COMPLETE:',output/'REPORT.md',flush=True)
    except BaseException as error:
        write_json(output/'status.json',dict(state='failed',smoke=args.smoke,error=repr(error),elapsed_seconds=time.perf_counter()-start))
        raise


def main():
    args = parser().parse_args()
    reference = Reference(args.reference_run)
    verify_training_source(reference)
    configure(args,reference)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data = Data(args.source_run)
    classes = reference.validate_data(data)
    print(f'CPU | methods={args.methods} | seeds={args.seeds} | epochs={args.epochs}; ITQ={args.itq_iterations} | 512 bits/BCH32/enrollment5',flush=True)
    if args.check_only:
        for method in args.methods:
            print(method,sizes(build(method,classes,args.seeds[0])))
        print('Inputs/reference/protocol checks passed; no training/output.')
        return
    run(args,data,reference,classes)


if __name__=='__main__':
    main()
