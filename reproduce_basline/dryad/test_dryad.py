"""Protocol leakage, actual BCH boundary and differentiable baseline checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from reproduce_basline.bch import BCHSketch
from .data import participants, make_plan, bank
from .evaluation import distance_many
from .models import build, mdh_loss, NEURAL
from .prepare import parse_name


def synthetic():
    rng = np.random.default_rng(5)
    groups = dict(face={str(i): list(range(i*12, (i+1)*12)) for i in range(276)},
                  fingerprint={(str(i+1), '2'): list(range(i*4, (i+1)*4)) for i in range(150)})
    arrays = dict(face=rng.normal(size=(276*12, 512)).astype(np.float32),
                  fingerprint=rng.normal(size=(600, 512)).astype(np.float32))
    files = dict(fingerprint=[f'2D Database/{i}_2_{j}.BMP' for i in range(1, 151) for j in range(1, 5)])
    return SimpleNamespace(groups=groups, arrays=arrays, files=files)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_splits_invariant_to_pairing_and_disjoint(self):
        data = synthetic()
        a, sa = participants(data, pairing_seed=17)
        b, sb = participants(data, pairing_seed=29)
        self.assertEqual(sa, sb)
        self.assertNotEqual(a, b)
        for field in ('face_person', 'fingerprint_person'):
            sets = [set(u[field] for u in a[s]) for s in ('train','validation','test')]
            self.assertEqual([len(s) for s in sets], [90,30,30])
            self.assertEqual(len(set.union(*sets)), 150)

    def test_four_rotations_and_enrollment_independence(self):
        data = synthetic(); groups, _ = participants(data)
        plans = [make_plan(data, groups['test'], 'test', fold=i) for i in range(4)]
        for user in range(30):
            self.assertEqual(len({p['query_finger'][user] for p in plans}), 4)
            self.assertEqual(len({p['query_face'][user] for p in plans}), 4)
            for plan in plans:
                self.assertNotIn(plan['query_face'][user], plan['enroll_face'][user])
                self.assertNotIn(plan['query_finger'][user], plan['enroll_finger'][user])
        original = bank(data, plans[0], 'cpu')['ef'].clone()
        data.arrays['face'][plans[0]['query_face']] = 1000
        torch.testing.assert_close(original, bank(data, plans[0], 'cpu')['ef'])

    def test_duplicate_participant_exclusion_precedes_pairing(self):
        data=synthetic()
        original, _ = participants(data)
        excluded = original['train'][0]['fingerprint_person']
        data.excluded_people = {excluded}
        a, sa = participants(data, pairing_seed=17)
        b, sb = participants(data, pairing_seed=29)
        self.assertEqual(sa,sb)
        self.assertEqual([len(a[s]) for s in ('train','validation','test')], [89,30,30])
        self.assertEqual(len(sa['unused_face_people']),127)
        self.assertFalse(any(u['fingerprint_person']==excluded for group in a.values() for u in group))
        self.assertEqual({u['face_person'] for u in a['test']}, {u['face_person'] for u in original['test']})

    def test_uppercase_filenames_and_loss_gradients(self):
        self.assertEqual(parse_name('2D Database/102_2_4.BMP'), (102,2,4))
        for method in NEURAL:
            torch.manual_seed(17)
            model = build(method, 3, 17)
            raw = model(torch.randn(3,512)/23, torch.randn(3,512)/23)
            self.assertEqual(raw.shape, (3,512))
            loss, _ = mdh_loss(model, raw, torch.arange(3))
            loss.backward()
            self.assertGreater(float(model.hash.weight.grad.abs().sum()), 0)

    def test_unimodal_ignores_other_input(self):
        f, p = torch.randn(3,512), torch.randn(3,512)
        for method in ('face_mdh','finger_mdh'):
            model = build(method, 3, 17).eval()
            first = model(f,p)
            other = model(f, p*3) if method == 'face_mdh' else model(f*3, p)
            torch.testing.assert_close(first, other)

    def test_metrics_do_not_count_same_user_across_rotations_as_impostor(self):
        data = synthetic(); groups, _ = participants(data)
        plans = [make_plan(data, groups['test'], 'test', fold=i) for i in range(4)]
        banks = [bank(data, p, 'cpu') for p in plans]
        value = distance_many(build('raw_face', 90, 17), banks, plans)
        self.assertEqual(value['genuine']['count'], 120)
        self.assertEqual(value['impostor']['count'], 3480)
        self.assertEqual(value['different_fingerprint_people']['count'], 3480)

    def test_real_bch_boundary(self):
        rng = np.random.default_rng(32)
        enrolled = rng.integers(0,2,size=(5,512),dtype=np.uint8)
        query = enrolled.copy()
        for row, count in enumerate((0,1,31,32,33)):
            query[row, rng.choice(512,count,replace=False)] ^= 1
        with TemporaryDirectory() as tmp:
            bch = BCHSketch(Path(tmp), 32)
            helpers = bch.sketch(enrolled)
            recovered, valid = bch.recover(query, helpers)
        exact = valid & (recovered == enrolled).all(1)
        np.testing.assert_array_equal(exact, [True,True,True,True,False])
        self.assertEqual(helpers.shape, (5,80))


if __name__ == '__main__':
    unittest.main()
