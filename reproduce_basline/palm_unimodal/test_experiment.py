import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.common.paths import ROOT
from reproduce_basline.models import mdh_loss
from reproduce_basline.run import save, restore
from reproduce_basline.dcca_fusion.models import DCCAFusionHash, ModelConfig
from reproduce_basline.palm_dcca.protocol import Data
from .models import CONDITIONS, build, input_from_bank, parameter_counts, state_digest
from .reference import Reference
from .reporting import cluster_delta, paired_comparisons, write_report
from .run import parser, configure


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.reference = Reference(ROOT/'reproduce_basline/results/palm_dcca_20261130_172042_663419')
        cls.data = Data(ROOT/'feature_extractors/results/palm_tau0_20261130_162649')

    def test_each_condition_uses_only_its_own_modality_and_has_gradients(self):
        for condition,(modality,_) in CONDITIONS.items():
            torch.manual_seed(9)
            model = build(condition, 6)
            a = torch.randn(8,512,requires_grad=True)
            b = torch.randn(8,512,requires_grad=True)
            x = dict(qf=a,qp=b)
            raw = model(input_from_bank(x,condition,'q'))
            self.assertEqual(raw.shape,(8,512))
            loss,_ = mdh_loss(model,raw,torch.arange(8)%6)
            loss.backward()
            used,ignored = (a,b) if modality=='palmprint' else (b,a)
            self.assertGreater(float(used.grad.abs().sum()),0.)
            self.assertIsNone(ignored.grad)
            with torch.no_grad():
                x['qp' if modality=='palmprint' else 'qf'] = torch.full_like(ignored,float('nan'))
                torch.testing.assert_close(model(input_from_bank(x,condition,'q')),raw,rtol=0,atol=0)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_capacity_control_has_exact_fusion_parameters_initialization_and_function(self):
        for kind in ('concat','gated'):
            torch.manual_seed(17); reference=DCCAFusionHash(ModelConfig(fusion=kind,classes=116))
            torch.manual_seed(17); control=build(f'pp_{kind}_control',116)
            self.assertEqual(parameter_counts(reference),parameter_counts(control))
            self.assertEqual(state_digest(reference),self.reference.initial_digest(kind,17))
            self.assertEqual(state_digest(reference),state_digest(control.core))
            x=torch.randn(7,512)
            torch.testing.assert_close(control(x),reference(x,x),rtol=0,atol=0)

    def test_checkpoint_roundtrip_and_batch_independent_inference(self):
        for condition in ('pp_single','pv_concat_control','pp_gated_control'):
            torch.manual_seed(3); model=build(condition,6).eval()
            x=torch.randn(6,512)
            torch.testing.assert_close(model(x)[:1],model(x[:1]),rtol=1e-5,atol=1e-5)
            model.beta.fill_(5.)
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'model.pt'; save(path,model,dict(condition=condition))
                other=build(condition,6); restore(path,other)
                torch.testing.assert_close(other(x),model(x),rtol=0,atol=0)
                self.assertEqual(float(other.beta),5.)

    def test_reference_rejects_different_plans_or_embedding_content(self):
        self.assertEqual(self.reference.validate_data(self.data),116)
        fake=copy.copy(self.data); fake.plans=copy.deepcopy(self.data.plans)
        fake.plans['test']['query'].reverse()
        with self.assertRaises(ValueError): self.reference.validate_data(fake)
        fake=copy.copy(self.data); fake.hashes=dict(self.data.hashes)
        fake.hashes[next(iter(fake.hashes))]='bad'
        with self.assertRaises(ValueError): self.reference.validate_data(fake)

    def test_bootstrap_is_paired_and_reports_known_change(self):
        control=np.zeros((3,5)); treatment=np.ones((3,5))
        draws=np.asarray([[0,0],[1,1],[0,1]])
        result=cluster_delta(treatment,control,['a','a','b','b','b'],draws)
        self.assertEqual(result['mean'],1.)
        self.assertEqual(result['person_bootstrap95'],[1.,1.])
        with self.assertRaises(ValueError): cluster_delta(treatment,control[:2],['a']*5,draws)

    def test_reference_merge_and_zero_delta_for_identical_control(self):
        rows=self.reference.comparison_rows()
        # Synthetic identical outcomes only to verify the reporting pipeline.
        controls=[dict(r,condition='pp_single',origin='test_fixture') for r in rows if r['condition']=='A_concat']
        paired=paired_comparisons(rows+controls,self.data.plans['test'],bootstrap=20)
        equal=next(p for p in paired if p['fusion']=='A_concat')
        self.assertEqual(equal['recovery_rate_change']['mean'],0.)
        self.assertEqual(equal['hamming_change']['mean'],0.)
        args=parser().parse_args([]); configure(args,self.reference)
        with tempfile.TemporaryDirectory() as directory:
            write_report(Path(directory),controls+rows,paired,args,1.)
            self.assertTrue((Path(directory)/'comparison.csv').is_file())
            self.assertIn('장문+장정맥 Concat',(Path(directory)/'REPORT.md').read_text())

    def test_training_settings_inherited_and_smoke_is_separate(self):
        args=parser().parse_args([]); configure(args,self.reference)
        self.assertEqual((args.epochs,args.seeds,args.batch_size,args.train_rounds,args.lr),(100,[17,29,43],32,4,.001))
        args=parser().parse_args(['--smoke']); configure(args,self.reference)
        self.assertEqual((args.epochs,args.seeds,args.train_rounds),(2,[17],1))
        self.assertEqual(self.reference.config['arguments']['seeds'],[17,29,43])


if __name__=='__main__':
    unittest.main()
