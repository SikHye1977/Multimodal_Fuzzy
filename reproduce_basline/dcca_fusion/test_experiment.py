"""CCA numerical behavior, gradient flow, leakage and matched-ablation checks."""
import copy
from types import SimpleNamespace
import unittest

import torch

from reproduce_basline.models import mdh_loss
from .cca import dcca_loss, fit_canonical, pearson_in_fixed_directions
from .models import DCCAFusionHash, ModelConfig, objective
from .run import parser, validate, select_global_weights


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_correlation_detects_pairing_and_orthogonal_rotation(self):
        torch.manual_seed(11)
        x = torch.randn(800, 5, dtype=torch.float64)
        rotation, _ = torch.linalg.qr(torch.randn(5, 5, dtype=torch.float64))
        y = x @ rotation+.02*torch.randn_like(x)
        self.assertGreater(float(-dcca_loss(x, y)), .99)
        self.assertLess(float(-dcca_loss(x, y[torch.randperm(len(y))])), .2)
        torch.testing.assert_close(dcca_loss(x, y), dcca_loss(x @ rotation, y), rtol=1e-7, atol=1e-7)

    def test_dcca_gradient_matches_finite_differences(self):
        torch.manual_seed(3)
        x = torch.randn(10, 3, dtype=torch.float64, requires_grad=True)
        y = torch.randn(10, 3, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a,b: dcca_loss(a,b,.05), (x,y), atol=1e-4))

    def test_regularized_rank_deficient_and_constant_inputs(self):
        torch.manual_seed(8)
        x = torch.randn(4, 12, dtype=torch.float64, requires_grad=True)
        y = torch.randn(4, 12, dtype=torch.float64, requires_grad=True)
        loss = dcca_loss(x,y)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all())
        self.assertAlmostEqual(float(dcca_loss(torch.ones(5,3), torch.ones(5,3))), 0.)
        with self.assertRaises(ValueError):
            dcca_loss(x[:1], y[:1])
        with self.assertRaises(ValueError):
            dcca_loss(x,y,ridge=0)

    def test_train_fitted_directions_generalize_without_refitting(self):
        torch.manual_seed(20)
        x = torch.randn(300,4)
        rotation, _ = torch.linalg.qr(torch.randn(4,4))
        fitted = fit_canonical(x, x @ rotation)
        saved = {key: value.clone() for key,value in fitted.items()}
        heldout = torch.randn(500,4)
        good = pearson_in_fixed_directions(heldout, heldout @ rotation, fitted)
        wrong = pearson_in_fixed_directions(heldout, torch.randn_like(heldout), fitted)
        self.assertGreater(good['mean_signed_correlation'], .99)
        self.assertLess(abs(wrong['mean_signed_correlation']), .15)
        for key in saved:
            torch.testing.assert_close(saved[key], fitted[key])

    def test_dcca_backpropagates_through_both_projection_branches(self):
        for fusion in ('concat','gated'):
            torch.manual_seed(17)
            model = DCCAFusionHash(ModelConfig(fusion, 24, 8, 32, 6))
            f, p = torch.randn(16,512)/23, torch.randn(16,512)/23
            out = model.forward_details(f,p)
            self.assertEqual(out['raw'].shape, (16,512))
            cca = dcca_loss(out['face'],out['finger'])
            grads = torch.autograd.grad(cca, [model.face[0].weight, model.finger[0].weight], retain_graph=True)
            for grad in grads:
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.abs().sum()),0.)
            total, _ = objective(model,out,torch.arange(16)%6,.1,.001,8)
            total.backward()
            self.assertGreater(float(model.hash.weight.grad.abs().sum()),0.)
            if fusion == 'gated':
                self.assertGreater(float(model.gate[0].weight.grad.abs().sum()),0.)

    def test_zero_weight_has_exact_baseline_gradients_and_same_initialization(self):
        torch.manual_seed(17)
        a = DCCAFusionHash(ModelConfig('concat',24,8,32,6))
        torch.manual_seed(17)
        b = DCCAFusionHash(a.config)
        for left,right in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(left,right,rtol=0,atol=0)
        f, p = torch.randn(16,512)/23, torch.randn(16,512)/23
        labels = torch.arange(16)%6
        expected,_ = mdh_loss(a,a(f,p),labels)
        actual,_ = objective(b,b.forward_details(f,p),labels,0.,.001,8)
        self.assertAlmostEqual(float(expected.detach()),float(actual.detach()),places=7)
        expected.backward(); actual.backward()
        for left,right in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(left.grad,right.grad,rtol=0,atol=0)

    def test_inference_is_per_sample_and_checkpoint_roundtrip(self):
        torch.manual_seed(5)
        model = DCCAFusionHash(ModelConfig('gated',24,8,32,6)).eval()
        f,p = torch.randn(5,512)/23, torch.randn(5,512)/23
        with torch.no_grad():
            together = model(f,p)
            alone = model(f[:1],p[:1])
            torch.testing.assert_close(alone,together[:1],atol=1e-6,rtol=1e-5)
            copied = DCCAFusionHash(model.config).eval()
            copied.load_state_dict(model.state_dict())
            torch.testing.assert_close(copied(f,p),together,rtol=0,atol=0)

    def test_weight_selection_uses_validation_globally_and_keeps_guard_priority(self):
        records=[]
        for fusion in ('concat','gated'):
            for seed in (17,29):
                for weight, passed, recovery in ((.01,True,.6),(.1,False,1.)):
                    records.append(dict(fusion=fusion,seed=seed,cca_weight=weight,guard_passed=passed,
                        validation=dict(genuine_macro_within_t=recovery,genuine_macro_hamming=30.,
                                        eer_discrete=.01,impostor=dict(within_t=.01)),
                        test=dict(genuine_exact_BCH=1000 if weight == .1 else -1000)))
        chosen,_ = select_global_weights(records,[.01,.1])
        self.assertEqual(chosen,dict(concat=.01,gated=.01))
        modified=copy.deepcopy(records)
        for record in modified:
            record['test']={'anything':'must not affect choices'}
        self.assertEqual(select_global_weights(modified,[.01,.1])[0],chosen)

    def test_invalid_arguments_are_rejected(self):
        for flags in (['--cca-ridge','0'],['--cca-weights','0'],['--cca-components','33'],
                      ['--epochs','0'],['--cca-weights','.1','.1']):
            args=parser().parse_args(['--device','cpu']+flags)
            with self.assertRaises(ValueError):
                validate(args)


if __name__ == '__main__':
    unittest.main()
