"""Verify the prior experiment before reusing any of its evaluation results."""
import json
from pathlib import Path

from scripts.common.paths import ROOT
from scripts.common.runtime import sha256
from reproduce_basline.dcca_fusion.models import DCCAFusionHash, ModelConfig
from .models import parameter_counts


def read(path):
    return json.loads(Path(path).read_text())


class Reference:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.config = read(self.directory/'config.json')
        status = read(self.directory/'status.json')
        self.lock = read(self.directory/'selection_complete.json')
        if status['state'] != 'complete' or status['smoke']:
            raise ValueError('Reference must be a completed, full palm_dcca run')
        if self.lock['test_used_for_selection'] or self.lock['epoch_zero_eligible']:
            raise ValueError('Incompatible reference model selection')
        if (self.config['n'], self.config['t'], self.config['threshold']) != (512, 32, 0):
            raise ValueError('Reference must use n=512, t=32, tau=0')
        self.plans = read(self.directory/'plans.json')
        self.rows = read(self.directory/'comparison.json')
        self.candidates = read(self.directory/'validation_candidates.json')
        self.hashes = {str(self.directory/name): sha256(self.directory/name) for name in
                       ('config.json', 'status.json', 'selection_complete.json', 'plans.json',
                        'comparison.json', 'validation_candidates.json')}
        for path, digest in self.lock['checkpoints'].items():
            if sha256(path) != digest:
                raise ValueError('Reference checkpoint changed: '+path)
            self.hashes[path] = digest
        # Reporting code may evolve; the representation/loss/protocol/BCH must match.
        relevant = ['reproduce_basline/dcca_fusion/models.py', 'reproduce_basline/models.py',
                    'reproduce_basline/protocol.py', 'reproduce_basline/palm_dcca/protocol.py',
                    'scripts/palm_tau0/data.py', 'scripts/palm_tau0/metrics.py',
                    'reproduce_basline/evaluation.py', 'reproduce_basline/bch.py',
                    'reproduce_basline/bch_bridge.cpp', 'BCH/BCH.cpp', 'BCH/BCH.hpp']
        for name in relevant:
            path = str(ROOT/name)
            if self.config['source_hashes'].get(path) != sha256(path):
                raise ValueError('Reference implementation changed; review comparability: '+name)
        expected = {(condition, seed) for condition in ('A_concat', 'B_concat_dcca', 'C_gated', 'D_gated_dcca')
                    for seed in self.config['arguments']['seeds']}
        if len(self.rows) != len(expected) or {(r['condition'],r['seed']) for r in self.rows} != expected:
            raise ValueError('Missing or duplicate reference endpoints')
        for row in self.rows:
            dest = self.directory/'evaluation'/f"{row['condition']}_seed{row['seed']}"
            for name in ('metrics.json', 'private_codes.npz', 'distances.npz'):
                self.hashes[str(dest/name)] = sha256(dest/name)

    def validate_data(self, data):
        if data.split != self.config['person_split'] or data.plans != self.plans:
            raise ValueError('Person split or enrollment/query plans differ from reference')
        # Permit a relocated copy, but require identical frozen input content.
        expected = {Path(k).name:v for k,v in self.config['input_hashes'].items()}
        current = {Path(k).name:v for k,v in data.hashes.items()}
        if expected != current:
            raise ValueError('Frozen extractors/embedding caches differ from reference')
        classes = len({r['identity'] for r in data.rows if r['person'] in data.split['train']})
        for c in self.candidates:
            if c['model_config'] != ModelConfig(fusion=c['fusion'], classes=classes).__dict__:
                raise ValueError('This control suite expects the original 128/32/512 architecture')
        return classes

    def initial_digest(self, fusion, seed):
        values = {r['initial_state_sha256'] for r in self.candidates
                  if r['fusion'] == fusion and r['seed'] == seed}
        if len(values) != 1:
            raise ValueError('Reference initial states are inconsistent')
        return values.pop()

    def comparison_rows(self):
        output = []
        for row in self.rows:
            fusion = 'concat' if 'concat' in row['condition'] else 'gated'
            candidate = next(c for c in self.candidates if (c['fusion'],c['seed'],c['cca_weight']) ==
                             (fusion,row['seed'],row['cca_weight']))
            if candidate['checkpoint'] not in self.lock['checkpoints']:
                raise ValueError('Comparison checkpoint was not locked')
            model = DCCAFusionHash(ModelConfig(**candidate['model_config']))
            dest = self.directory/'evaluation'/f"{row['condition']}_seed{row['seed']}"
            metric = read(dest/'metrics.json')
            output.append(dict(condition=row['condition'], seed=row['seed'], epoch=row['epoch'],
                origin='existing_fusion', cca_weight=row['cca_weight'],
                validation_guard_passed=candidate['guard_passed'],
                **parameter_counts(model),
                genuine_hd=row['genuine_hd'], genuine_within32=row['genuine_within32'],
                genuine_exact_BCH=row['genuine_exact_BCH'], impostor_hd=row['impostor_hd'],
                impostor_exact_BCH=row['impostor_exact_BCH'],
                same_person_other_hand_exact_BCH=row['same_person_other_hand_exact_BCH'],
                eer=row['eer'], variable_bits=row['variable_bits'], constant_probe=row['constant_probe'],
                genuine_count=metric['bch']['genuine_same_hand']['count'],
                impostor_count=metric['bch']['impostor_different_person']['count'],
                evaluation_dir=str(dest)))
        return output

    def unchanged(self):
        return all(sha256(path) == digest for path,digest in self.hashes.items())
