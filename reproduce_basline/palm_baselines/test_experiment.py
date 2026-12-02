import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.common.paths import ROOT
from reproduce_basline.models import mdh_loss
from reproduce_basline.dcca_fusion.models import DCCAFusionHash,ModelConfig
from reproduce_basline.run import restore
from reproduce_basline.bch import BCHSketch
from reproduce_basline.dcca_fusion.run import Reporter
from reproduce_basline.palm_dcca.protocol import Data
from reproduce_basline.palm_unimodal.reference import Reference,read
from .learning import NEURAL,build,sizes,calibration_pool
from .evaluation import evaluate
from .reporting import paired_comparisons,report
from .run import parser,configure


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.reference = Reference(ROOT/'reproduce_basline/results/palm_dcca_20261130_172042_663419')
        cls.data = Data(ROOT/'feature_extractors/results/palm_tau0_20261130_162649')

    def test_external_models_forward_backward_and_parameter_counts(self):
        for method in NEURAL:
            torch.manual_seed(17)
            model = build(method,116,17)
            a,b = [torch.nn.functional.normalize(torch.randn(8,512),dim=1) for _ in range(2)]
            a.requires_grad_(); b.requires_grad_()
            raw = model(a,b)
            self.assertEqual(raw.shape,(8,512))
            loss,_ = mdh_loss(model,raw,torch.arange(8))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertGreater(float(a.grad.abs().sum()),0)
            self.assertGreater(float(b.grad.abs().sum()),0)
            self.assertEqual(sizes(model)['training_parameters']-sizes(model)['inference_parameters'],116*513)
            with torch.no_grad():
                torch.testing.assert_close(model(a,b)[:1],model(a[:1],b[:1]),rtol=1e-5,atol=1e-5)

    def test_pca_pool_never_uses_held_out_embeddings(self):
        original,details = calibration_pool(self.data)
        self.assertEqual(original.shape,(1856,1024))
        poisoned = copy.copy(self.data)
        poisoned.embeddings = [x.copy() for x in self.data.embeddings]
        held_out = np.concatenate((self.data.indices['val'],self.data.indices['test']))
        for x in poisoned.embeddings:
            x[held_out] = np.nan
        other,_ = calibration_pool(poisoned)
        torch.testing.assert_close(original,other,rtol=0,atol=0)
        self.assertTrue(torch.isfinite(other).all())
        for item in details:
            plan = item['plan']
            self.assertFalse(set(np.asarray(plan['enrollment']).ravel()) & set(plan['query']))
            self.assertTrue(all(u['person'] in self.data.split['train'] for u in plan['users']))

    def test_protocol_and_training_settings_match_reference(self):
        self.assertEqual(self.reference.validate_data(self.data),116)
        args = parser().parse_args([]); configure(args,self.reference)
        self.assertEqual((args.epochs,args.seeds,args.train_rounds,args.itq_iterations),(100,[17,29,43],4,50))
        smoke = parser().parse_args(['--smoke']); configure(smoke,self.reference)
        self.assertEqual((smoke.epochs,smoke.seeds,smoke.itq_iterations),(2,[17],2))

    def test_evaluator_reproduces_locked_reference_bch_and_swap_results(self):
        row = next(r for r in self.reference.rows if r['condition']=='B_concat_dcca' and r['seed']==17)
        candidate = next(r for r in self.reference.candidates if
            r['fusion']=='concat' and r['seed']==17 and r['cca_weight']==row['cca_weight'])
        model = DCCAFusionHash(ModelConfig(**candidate['model_config']))
        restore(candidate['checkpoint'],model)
        old = self.reference.directory/'evaluation/B_concat_dcca_seed17'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = evaluate(model,self.data,BCHSketch(root/'bch',32),root/'evaluation',Reporter(root,True))
            with np.load(root/'evaluation/distances.npz') as a,np.load(old/'distances.npz') as b:
                np.testing.assert_array_equal(a['hamming'],b['hamming'])
                np.testing.assert_array_equal(a['exact'],b['exact'])
            for key in ('genuine_exact_BCH','impostor_exact_BCH','replace_palmprint','replace_palmvein'):
                self.assertEqual(result[key],row[key])

    def test_paired_report_reads_saved_outcomes_without_test_selection(self):
        originals = [r for r in self.reference.comparison_rows() if r['condition']=='B_concat_dcca']
        for r in originals:
            probes = read(Path(r['evaluation_dir'])/'metrics.json')['modality_probes']
            r.update({k:probes[k]['exact_recovery'] for k in ('replace_palmprint','replace_palmvein')})
        copies = [dict(r,condition='mdh_fca',origin='fixture_only') for r in originals]
        paired = paired_comparisons(originals+copies,self.data.plans['test'],20)
        self.assertEqual(paired[0]['recovery_rate_change']['mean'],0)
        self.assertEqual(paired[0]['hamming_change']['mean'],0)
        with self.assertRaises(ValueError): paired_comparisons(originals+copies+copies[:1],self.data.plans['test'],20)
        args = parser().parse_args([]); configure(args,self.reference)
        with tempfile.TemporaryDirectory() as directory:
            report(Path(directory),originals+copies,paired,args,1.)
            self.assertIn('MDH-FCA',(Path(directory)/'REPORT.md').read_text())


if __name__=='__main__':
    unittest.main()
