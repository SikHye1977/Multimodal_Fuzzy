"""Match architecture, initialization and DCCA search for PP+PP and PV+PV."""
import argparse
import ast
from datetime import datetime
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from scripts.common.paths import ROOT
from scripts.common.runtime import sha256, write_json
from reproduce_basline.bch import BCHSketch
from reproduce_basline.run import restore
from reproduce_basline.dcca_fusion.run import Reporter
from reproduce_basline.palm_dcca.protocol import Data
from reproduce_basline.palm_dcca.run import train
from reproduce_basline.palm_unimodal.reference import Reference
from reproduce_basline.palm_unimodal.models import build, parameter_counts
from reproduce_basline.palm_unimodal.evaluation import evaluate
from .protocol import MODALITIES, SameModalityData, configure, select_endpoints
from .reporting import comparisons, write_report


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--reference-run', type=Path,
                   default=ROOT/'reproduce_basline/results/palm_dcca_20261130_172042_663419')
    p.add_argument('--source-run', type=Path, default=None)
    p.add_argument('--output-dir', type=Path, default=ROOT/'reproduce_basline/results')
    p.add_argument('--modalities', nargs='+', choices=list(MODALITIES), default=list(MODALITIES))
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--smoke', action='store_true')
    return p


def executable_source_without_report(source):
    tree = ast.parse(source)
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.FunctionDef) and node.name == 'report')]
    return ast.dump(tree, include_attributes=False)


def verify_training_source(reference):
    # These are imported directly so a changed trainer/CCA implementation must
    # not silently become a matched comparison with the old fusion results.
    trainer = 'reproduce_basline/palm_dcca/run.py'
    original = reference.directory/'source'/trainer
    expected = reference.config['source_hashes'][str(ROOT/trainer)]
    if sha256(original) != expected:
        raise ValueError('Original trainer snapshot changed')
    # The old run's report formatting was corrected after it completed. Permit
    # report-only edits, while checking ALL remaining executable syntax.
    if executable_source_without_report(original.read_text()) != executable_source_without_report((ROOT/trainer).read_text()):
        raise ValueError('Reference training implementation changed: ' + trainer)
    reference.hashes[str(original)] = expected
    for name in ('reproduce_basline/dcca_fusion/run.py',
                 'reproduce_basline/dcca_fusion/cca.py',
                 'reproduce_basline/run.py', 'scripts/common/runtime.py'):
        path = str(ROOT/name)
        if reference.config['source_hashes'].get(path) != sha256(path):
            raise ValueError('Reference training implementation changed: ' + name)


class ScopedReporter:
    def __init__(self, reporter, modality):
        self.reporter, self.modality = reporter, modality

    def update(self, event, force=False):
        self.reporter.update(dict(event, detail=f"{self.modality}+{self.modality} | {event.get('detail','')}"), force)


def snapshot(output, reference):
    files = set(Path(p) for p in reference.config['source_hashes'])
    for directory in (Path(__file__).parent, ROOT/'reproduce_basline/palm_unimodal'):
        files.update(directory.glob('*.py'))
        files.update(directory.glob('*.md'))
    files.update((ROOT/'feature_extractors/run.sh', ROOT/'scripts/common/paths.py'))
    hashes = {}
    for source in sorted(files):
        dest = output/'source'/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        hashes[str(source)] = sha256(source)
    return hashes


def run(args, data, reference, classes):
    output = args.output_dir/(('SMOKE_' if args.smoke else '') +
                              'palm_dcca_controls_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    print('OUTPUT:', output, flush=True)
    reporter = Reporter(output, args.smoke)
    start = time.perf_counter()
    try:
        hashes = snapshot(output, reference)
        write_json(output/'config.json', dict(
            arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            source_hashes=hashes, frozen_input_hashes=data.hashes, reference_hashes=reference.hashes,
            person_split=data.split, n=512, t=32, threshold=0, device='cpu',
            torch=str(torch.__version__), numpy=np.__version__, extractors_frozen=True,
            optimizer=dict(name='Adam', lr=args.lr, weight_decay=1e-5, clip_norm=5),
            loss=dict(quantization_weight=.01, balance_weight=.01, cca_ridge=.001, cca_components=32),
            fixed_lambda_origin='previous fusion VALIDATION selection',
            reference_test_already_observed=True, test_used_for_selection=False))
        write_json(output/'plans.json', data.plans)
        weights = [0.] + args.cca_weights
        total = len(args.modalities)*len(args.seeds)*len(weights)*args.epochs
        records = []
        for seed in args.seeds:
            for modality in args.modalities:
                view = SameModalityData(data, modality)
                for weight in weights:
                    directory = output/'training'/f'{modality}_lambda{weight:g}_seed{seed}'
                    directory.mkdir(parents=True)
                    print(f'CONTROL {modality}+{modality} | lambda={weight:g} | seed={seed}', flush=True)
                    # Exact old trainer, loss, batch order and validation selector.
                    record = train(view, args, directory, 'concat', weight, seed, ScopedReporter(reporter,modality),
                                   len(records)*args.epochs, total, start)
                    if record['initial_state_sha256'] != reference.initial_digest('concat', seed):
                        raise AssertionError('Control/fusion initial states differ')
                    records.append(dict(record, modality=modality))
                    write_json(output/'validation_candidates.json', records)
        endpoints, chosen, choices = select_endpoints(
            records, args.modalities, args.seeds, args.cca_weights, args.fixed_weight)
        frozen = {r['checkpoint']:sha256(r['checkpoint']) for r in endpoints}
        write_json(output/'selection_complete.json', dict(
            selected_weights=chosen, fixed_weight=args.fixed_weight, validation_choices=choices,
            endpoints=endpoints, new_checkpoints=frozen, reference_checkpoints=reference.lock['checkpoints'],
            epoch_zero_eligible=False, test_used_for_selection=False, locked_at=datetime.now().isoformat()))
        # Only now may new models see TEST. Coincident fixed/tuned checkpoints
        # are evaluated once; both pre-specified comparison labels remain.
        bch = BCHSketch(output/'bch', 32)
        results, rows = {}, []
        evaluation_started = time.perf_counter()
        for record in endpoints:
            checkpoint = record['checkpoint']
            if checkpoint not in results:
                condition = f"{record['modality']}_concat_control"
                model = build(condition, classes)
                restore(checkpoint, model.core)
                name = f"{record['modality']}_lambda{record['cca_weight']:g}_seed{record['seed']}"
                reporter.update(dict(stage='evaluation', detail=name, done=len(results), total=len(frozen)), True)
                result = evaluate(model, data, condition, bch, output/'evaluation'/name, reporter)
                results[checkpoint] = dict(**parameter_counts(model), **result)
                elapsed_evaluation = time.perf_counter()-evaluation_started
                reporter.update(dict(stage='evaluation', detail=name, done=len(results), total=len(frozen),
                    eta_seconds=elapsed_evaluation/len(results)*(len(frozen)-len(results))), True)
            rows.append(dict(condition=record['condition'], seed=record['seed'], epoch=record['epoch'],
                origin='new_same_modality', modality=record['modality'], selection_kind=record['selection_kind'],
                cca_weight=record['cca_weight'], checkpoint=checkpoint,
                validation_guard_passed=record['guard_passed'], **results[checkpoint]))
            write_json(output/'control_results.json', rows)
        if not args.smoke:
            rows.extend(r for r in reference.comparison_rows() if r['condition'] in ('A_concat','B_concat_dcca'))
        # Matching architecture includes the temporary TRAIN-only classifier.
        if len({(r['training_parameters'],r['inference_parameters']) for r in rows}) != 1:
            raise AssertionError('Comparison parameter counts differ')
        paired = comparisons(rows, data.plans['test'], args.bootstrap)
        if not data.unchanged() or not reference.unchanged():
            raise RuntimeError('Inputs or old results changed during this run')
        if not all(sha256(p)==h for p,h in hashes.items()) or not all(sha256(p)==h for p,h in frozen.items()):
            raise RuntimeError('Source or selected checkpoints changed during this run')
        elapsed = time.perf_counter()-start
        write_report(output, rows, paired, args, elapsed)
        write_json(output/'status.json', dict(state='complete', smoke=args.smoke, elapsed_seconds=elapsed,
            trained_models=len(records), evaluated_new_checkpoints=len(results),
            reference_models=sum(r['origin']=='existing_fusion' for r in rows),
            inputs_unchanged=True, reference_unchanged=True, sources_unchanged=True,
            checkpoints_unchanged=True, test_used_for_selection=False))
        print('COMPLETE:', output/'REPORT.md', flush=True)
    except BaseException as error:
        write_json(output/'status.json', dict(state='failed', smoke=args.smoke,
            error=repr(error), elapsed_seconds=time.perf_counter()-start))
        raise


def main():
    args = parser().parse_args()
    reference = Reference(args.reference_run)
    verify_training_source(reference)
    configure(args, reference)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data = Data(args.source_run)
    classes = reference.validate_data(data)
    print(f'CPU | {args.modalities} | seeds={args.seeds} | {args.epochs} epochs | '
          f'lambda grid={[0.]+args.cca_weights}, matched lambda={args.fixed_weight:g} | '
          'enrollment=5, query=1 | 512 bits, BCH t=32', flush=True)
    if args.check_only:
        for modality in args.modalities:
            print(modality, parameter_counts(build(f'{modality}_concat_control', classes)), flush=True)
        print('Input/split/source/reference checks passed; no training/output created.')
        return
    run(args, data, reference, classes)


if __name__ == '__main__':
    main()
