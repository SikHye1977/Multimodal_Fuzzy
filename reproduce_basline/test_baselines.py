"""Tests of the scientific protocol, losses, quantizer and real BCH boundary."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .bch import BCHSketch
from .evaluation import distance_metrics, reconstruction_metrics
from .models import NEURAL, LinearHash, NeuralHash, fit_pca, itq_step, mdh_loss
from .protocol import assert_disjoint, bank, identity_batches, make_plan
from .run import aggregate, choice_keys, parser, restore, save, validate


def fake_data():
    rng = np.random.default_rng(312)
    users = [dict(face_person=str(i), fingerprint_person="057", finger_id=str(i//2)) for i in range(4)]
    arrays = {m: rng.normal(size=(32 if m == "face" else 16, 512)).astype(np.float32)
              for m in ("face", "fingerprint")}
    groups = dict(face={str(i): list(range(8*i, 8*(i+1))) for i in range(4)},
                  fingerprint={("057", str(i)): list(range(8*i, 8*(i+1))) for i in range(2)})
    return SimpleNamespace(arrays=arrays, groups=groups), users


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_gradients_and_independent_queries(self):
        for method in NEURAL:
            torch.manual_seed(17)
            model = NeuralHash(method, 4, hidden=32)
            face, finger = torch.randn(4, 512)/23, torch.randn(4, 512)/23
            raw = model(face, finger)
            self.assertEqual(raw.shape, (4, 512))
            loss, _ = mdh_loss(model, raw, torch.arange(4))
            loss.backward()
            for name in ("face", "finger", "hash"):
                grad = getattr(model, name).weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.abs().sum()), 0)
            model.eval()
            own = model(face[:1], finger[:1])
            other = model(torch.cat((face[:1], 100*face[1:])), finger)
            torch.testing.assert_close(own, other[:1], atol=1e-5, rtol=1e-5)

    def test_paper_loss_axes_are_per_sample(self):
        model = NeuralHash("mdh_fca", 2, hidden=8)
        raw = torch.tensor([[2., 2., -2., -2.], [2., 2., -2., -2.]]).repeat(1, 128)
        _, terms = mdh_loss(model, raw, torch.tensor([0, 1]))
        # All samples have the same code: per-sample balance is still zero!
        self.assertEqual(float(terms["balance"]), 0.)
        self.assertAlmostEqual(float(terms["quantization"]), -2*float(torch.tanh(torch.tensor(2.)))**2, places=5)

    def test_itq_rotation_and_objective(self):
        torch.manual_seed(7)
        v = torch.randn(80, 12, dtype=torch.float64)
        r, _ = torch.linalg.qr(torch.randn(12, 12, dtype=torch.float64))
        for _ in range(5):
            before = (1-(v@r).abs()).square().mean()
            r = itq_step(v, r)
            after = (1-(v@r).abs()).square().mean()
            self.assertLessEqual(float(after), float(before)+1e-12)
            torch.testing.assert_close(r.T@r, torch.eye(12, dtype=torch.float64), atol=1e-12, rtol=1e-12)

    def test_pca_train_center_and_reload(self):
        torch.manual_seed(4)
        x = torch.randn(50, 20, dtype=torch.float64)
        mean, projection, retained = fit_pca(x, 10)
        torch.testing.assert_close(((x-mean)@projection).mean(0), torch.zeros(10, dtype=torch.float64), atol=1e-12, rtol=0)
        self.assertGreater(retained, 0)
        self.assertLessEqual(retained, 1)
        with self.assertRaises(ValueError):
            fit_pca(x, 512)
        model = LinearHash("itq", 11)
        f, p = torch.randn(3, 512), torch.randn(3, 512)
        with TemporaryDirectory() as tmp:
            save(Path(tmp)/"fit.pt", model, dict(epoch=None))
            loaded = LinearHash("itq", 99)
            restore(Path(tmp)/"fit.pt", loaded)
            torch.testing.assert_close(model(f, p), loaded(f, p))

    def test_shared_finger_capture_separation(self):
        data, users = fake_data()
        plan = make_plan(data, users, "test", 5, 2026)
        assert_disjoint(plan)
        self.assertEqual(len(plan["labels"]), 12)
        self.assertFalse(set(sum(plan["enroll_finger"], [])) & set(plan["query_finger"]))
        x = bank(data, plan, "cpu")
        before = x["ef"].clone()
        data.arrays["face"][plan["query_face"]] += 100
        torch.testing.assert_close(bank(data, plan, "cpu")["ef"], before)
        bad = copy.deepcopy(plan)
        bad["query_face"][0] = bad["enroll_face"][0][0]
        with self.assertRaises(ValueError):
            assert_disjoint(bad)

    def test_batch_remainder_and_collapse_guard(self):
        p = dict(users=[None]*9, labels=np.repeat(np.arange(9), 3).tolist())
        batches = list(identity_batches(p, 4, 1, np.random.default_rng(7)))
        self.assertEqual(sorted(np.concatenate([a for a, _ in batches])), list(range(9)))
        self.assertTrue(all(len(a) > 1 for a, _ in batches))
        data, users = fake_data()
        plan = make_plan(data, users, "test", 5, 2026)
        m = distance_metrics(np.zeros((4,512), np.uint8), np.zeros((12,512), np.uint8), plan, 32)
        keys, reasons = choice_keys(m, parser().parse_args([]))
        self.assertTrue(reasons)
        self.assertEqual(keys["best_eer"][0], 0)
        self.assertIsNone(m["different_fingerprint_people"]["mean"])

    def test_false_candidate_is_not_recovery(self):
        data, users = fake_data()
        plan = make_plan(data, users, "test", 5, 2026)
        class WrongDecoder:
            def recover(self, queries, helpers):
                return np.ones_like(queries), np.ones(len(queries), bool)
        result = reconstruction_metrics(np.zeros((4,512), np.uint8), np.zeros((12,512), np.uint8),
            np.zeros((4,80), np.uint8), plan, WrongDecoder(), "test")
        self.assertEqual(result["genuine"]["exact_recovery"], 0)
        self.assertEqual(result["genuine"]["wrong_candidate"], 1)

    def test_missing_groups_remain_null(self):
        rows = [dict(method="itq", endpoint="fitted", split="test", seed=s, score=v, unavailable=None)
                for s, v in ((17, .1), (29, .3))]
        row = aggregate(rows)[0]
        self.assertAlmostEqual(row["score_mean"], .2)
        self.assertIsNone(row["unavailable_mean"])

    def test_fixed_t_and_input_validation(self):
        args = parser().parse_args(["--check-only"])
        args.bch_t = 33
        with self.assertRaises(ValueError):
            validate(args)
        with self.assertRaises(ValueError):
            BCHSketch("/tmp/unused_baseline_bch", 33)
        with self.assertRaises(ValueError):
            NeuralHash("mdh_fca", 3)(torch.zeros(2, 511), torch.zeros(2, 511))

    def test_actual_bch_up_to_32(self):
        rng = np.random.default_rng(51)
        enrolled = rng.integers(0, 2, (24,512), dtype=np.uint8)
        query = enrolled.copy()
        for i in range(len(query)):
            count = (0, 1, 16, 31, 32, 33)[i % 6]
            query[i, rng.choice(512, count, replace=False)] ^= 1
        with TemporaryDirectory() as tmp:
            bch = BCHSketch(tmp, 32)
            helpers = bch.sketch(enrolled)
            self.assertEqual(helpers.shape, (24,80))
            recovered, valid = bch.recover(query, helpers)
        exact = valid & (recovered == enrolled).all(1)
        within = (query != enrolled).sum(1) <= 32
        self.assertTrue(exact[within].all())
        self.assertFalse(exact[~within].any())


if __name__ == "__main__":
    unittest.main()
