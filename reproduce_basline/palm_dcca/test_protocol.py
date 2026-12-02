import unittest
from types import SimpleNamespace

import numpy as np
import torch

from scripts.common.paths import ROOT
from scripts.palm_tau0.data import enrollment_plan
from .protocol import Data,bank,distances
from .diagnostics import person_shuffle,capture_shuffle,correlations


class Tests(unittest.TestCase):
    def test_paired_split_and_five_shot_protocol(self):
        data=Data(ROOT/'feature_extractors/results/palm_tau0_20261130_162649')
        self.assertEqual([len(data.indices[s]) for s in ('train','val','test')],[1159,396,399])
        for split,plan in data.plans.items():
            b=bank(data,plan)
            self.assertEqual(b['ef'].shape,(40,512))
            self.assertEqual(b['qf'].shape,b['qp'].shape)
            self.assertTrue(torch.allclose(b['ef'].norm(dim=1),torch.ones(40),atol=1e-5))
            for field in ('enrollment','query','labels'):
                regenerated=enrollment_plan(data.rows,data.split[split],101)
                self.assertEqual(plan[field],regenerated[field])

    def test_null_controls_preserve_or_break_identity_as_intended(self):
        rows=[dict(person=str(p),hand=h,capture=c,identity=f'{p}_{h}')
              for p in range(4) for h in 'LR' for c in range(1,5)]
        rng=np.random.default_rng(7)
        for _ in range(15):
            wrong=person_shuffle(rows,rng)
            for i,j in enumerate(wrong):
                self.assertNotEqual(rows[i]['person'],rows[j]['person'])
                self.assertEqual(rows[i]['hand'],rows[j]['hand'])
                self.assertEqual(rows[i]['capture'],rows[j]['capture'])
            within=capture_shuffle(rows,rng)
            self.assertEqual(sorted(within),list(range(len(rows))))
            for i,j in enumerate(within):
                self.assertEqual(rows[i]['identity'],rows[j]['identity'])
                self.assertNotEqual(rows[i]['capture'],rows[j]['capture'])

    def test_constant_codes_cannot_pass_security_guard(self):
        plan=dict(users=[dict(person='a'),dict(person='a'),dict(person='b'),dict(person='b')],labels=[0,1,2,3])
        values,hd=distances(np.ones((4,512),np.uint8),np.ones((4,512),np.uint8),plan)
        self.assertEqual(values['impostor']['count'],8)
        self.assertEqual(values['same_person_other_hand']['count'],4)
        self.assertEqual(values['impostor']['within_t'],1.)
        self.assertEqual(values['constant_probe_within_t'],1.)
        self.assertEqual(values['variable_bits'],0)


if __name__=='__main__':
    unittest.main()
