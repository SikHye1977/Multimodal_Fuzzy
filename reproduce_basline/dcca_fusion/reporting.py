"""Matched-seed contrasts, without selecting the best TEST seed or lambda."""
import numpy as np

from scripts.common.runtime import write_csv, write_json
from reproduce_basline.dryad.run import aggregate


def write_report(output, rows, smoke, selected_weights):
    summary = aggregate(rows)
    write_csv(output/'aggregate.csv', list(summary[0]), summary)
    pairing = aggregate(rows, True)
    write_csv(output/'aggregate_by_pairing.csv', list(pairing[0]), pairing)
    lookup = {(r['method'], r['seed'], r['pairing_seed']): r for r in rows}
    deltas = []
    for treated, control in [('B_concat_dcca', 'A_concat'), ('D_gated_dcca', 'C_gated')]:
        for r in rows:
            if r['method'] != treated:
                continue
            base = lookup[control, r['seed'], r['pairing_seed']]
            values = dict(comparison=treated+' minus '+control, seed=r['seed'], pairing_seed=r['pairing_seed'])
            for name in ('genuine_HD', 'genuine_p95', 'genuine_exact_BCH', 'impostor_exact_BCH',
                         'replaced_face_BCH', 'replaced_finger_BCH', 'test_correlation'):
                values[name+'_delta'] = r[name]-base[name]
            deltas.append(values)
    write_csv(output/'paired_deltas.csv', list(deltas[0]), deltas)
    write_json(output/'paired_summary.json', {
        label: {metric: dict(mean=float(np.mean([r[metric] for r in deltas if r['comparison'] == label])),
                            std=float(np.std([r[metric] for r in deltas if r['comparison'] == label])))
                for metric in deltas[0] if metric.endswith('_delta')}
        for label in sorted({r['comparison'] for r in deltas})})
    lines = ['# DCCA + fusion: frozen MUCT / Dryad, 512 bits, BCH t=32', '',
             '**SMOKE ONLY: not research performance.**' if smoke else
             'Exploratory comparison. Mean ± population SD over the specified seeds and virtual mappings.', '',
             f'Validation-selected global DCCA weights: {selected_weights}.',
             'A/B have identical architectures; C/D have identical architectures. Only the DCCA loss weight differs.',
             'Epoch 0 is diagnostic only. All epochs/lambdas were selected on VALIDATION before any TEST evaluation.', '',
             '| Condition | Runs | HD | P95 | Exact BCH | Impostor BCH | Face swapped | Finger swapped | TEST corr |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in summary:
        def fmt(key, percent=False):
            scale = 100 if percent else 1
            return f"{scale*row[key+'_mean']:.3f} ± {scale*row[key+'_std']:.3f}"+('%' if percent else '')
        lines.append(f"| {row['method']} | {row['runs']} | {fmt('genuine_HD')} | {fmt('genuine_p95')} | "
                     f"{fmt('genuine_exact_BCH', True)} | {fmt('impostor_exact_BCH', True)} | "
                     f"{fmt('replaced_face_BCH', True)} | {fmt('replaced_finger_BCH', True)} | {fmt('test_correlation')} |")
    lines += ['', '## Interpretation', '',
              '- Use paired_deltas.csv for B−A and D−C (rates there are fractions, not percentage points).',
              '- An increase in correlation alone does not establish improved biometric recovery.',
              '- Check all one-sided swaps and guard failures alongside genuine recovery.',
              '- CCA diagnostic directions are fitted on TRAIN, never on validation/test. Shuffled-pair diagnostics are included.',
              '- The modalities are virtual pairings, not paired measurements from the same real people.',
              '- 3 enrollment images averaged, 1 query. Four capture rotations are correlated observations.',
              '- Seeds/mappings reuse real participants; their SD is not an independent-population confidence interval.',
              '- Additional storage contains no personal tau. Existing BCH sketch only; no complete FE or security-bit guarantee.',
              '- These matched projection controls are not layer-for-layer copies of the earlier MDH-FCA or GMU models.',
              '- DCCA + fusion/hash is an existing family of ideas; this experiment alone establishes no architectural novelty.']
    (output/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
