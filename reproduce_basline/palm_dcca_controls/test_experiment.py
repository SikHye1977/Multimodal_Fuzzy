import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.common.paths import ROOT
from reproduce_basline.dcca_fusion.models import DCCAFusionHash, ModelConfig, objective
from reproduce_basline.palm_dcca.protocol import bank
from reproduce_basline.palm_unimodal.models import build, parameter_counts, state_digest
from reproduce_basline.palm_unimodal.reference import Reference
from reproduce_basline.run import save, restore
from .protocol import SameModalityData, configure, select_endpoints
from .reporting import comparisons, write_report
from .run import parser, verify_training_source, executable_source_without_report


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.reference = Reference(ROOT/'reproduce_basline/results/palm_dcca_20261130_172042_663419')

    def test_only_requested_modality_reaches_both_branches(self):
        rng = np.random.default_rng(5)
        original = SimpleNamespace(embeddings=[rng.normal(size=(12,512)).astype('float32') for _ in range(2)])
        plan = dict(enrollment=[list(range(5)),list(range(6,11))], query=[5,11])
        for modality, used in (('pp',0), ('pv',1)):
            poisoned = copy.copy(original)
            poisoned.embeddings = list(original.embeddings)
            poisoned.embeddings[1-used] = np.full((12,512),np.nan,dtype='float32')
            view = SameModalityData(poisoned,modality)
            self.assertIs(view.embeddings[0],original.embeddings[used])
            self.assertIs(view.embeddings[0],view.embeddings[1])
            values = bank(view,plan)
            for stage in ('e','q'):
                torch.testing.assert_close(values[stage+'f'],values[stage+'p'],rtol=0,atol=0)
                self.assertTrue(torch.isfinite(values[stage+'f']).all())
            torch.testing.assert_close(values['qp'],torch.from_numpy(original.embeddings[used][[5,11]]))
        with self.assertRaises(ValueError): SameModalityData(original,'invalid')

    def test_capacity_initialization_and_dcca_gradient(self):
        torch.manual_seed(17)
        model = DCCAFusionHash(ModelConfig(fusion='concat',classes=116))
        self.assertEqual(state_digest(model),self.reference.initial_digest('concat',17))
        torch.manual_seed(17)
        wrapper = build('pv_concat_control',116)
        self.assertEqual(parameter_counts(model),parameter_counts(wrapper))
        self.assertEqual(state_digest(model),state_digest(wrapper.core))
        self.assertNotEqual(model.face[0].weight.data_ptr(),model.finger[0].weight.data_ptr())
        x = torch.nn.functional.normalize(torch.randn(40,512),dim=1)
        out = model.forward_details(x,x)
        loss, parts = objective(model,out,torch.arange(40)%116,1.,.001,32,.01,.01)
        gradients = torch.autograd.grad(parts['cca_loss'],
            (model.face[0].weight,model.finger[0].weight),retain_graph=True)
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum()>0 for g in gradients))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        torch.testing.assert_close(wrapper(x),out['raw'],rtol=0,atol=0)

    def test_training_checkpoint_loads_into_single_input_evaluator(self):
        torch.manual_seed(3)
        core = DCCAFusionHash(ModelConfig(fusion='concat',classes=6)).eval()
        core.beta.fill_(5.)
        x = torch.randn(5,512)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'best.pt'
            save(path,core,dict(epoch=1))
            single = build('pp_concat_control',6).eval()
            restore(path,single.core)
            torch.testing.assert_close(single(x),core(x,x),rtol=0,atol=0)
            torch.testing.assert_close(single(x)[:1],single(x[:1]),rtol=1e-5,atol=1e-5)
            self.assertEqual(float(single.beta),5.)

    def test_validation_selection_matches_reference_and_ignores_test_fields(self):
        candidates = [dict(r,modality='pv') for r in self.reference.candidates if r['fusion']=='concat']
        weights = self.reference.config['arguments']['cca_weights']
        seeds = self.reference.config['arguments']['seeds']
        fixed = self.reference.lock['selected_weights']['concat']
        endpoints, chosen, _ = select_endpoints(candidates,['pv'],seeds,weights,fixed)
        self.assertEqual(chosen['pv'],fixed)
        self.assertEqual(len(endpoints),3*len(seeds))
        for record in candidates:
            record['test_score'] = 1e30 if record['cca_weight'] != fixed else -1e30
        self.assertEqual(select_endpoints(candidates,['pv'],seeds,weights,fixed)[1],chosen)
        with self.assertRaises(ValueError): select_endpoints(candidates[:-1],['pv'],seeds,weights,fixed)
        with self.assertRaises(ValueError): select_endpoints(candidates+[candidates[0]],['pv'],seeds,weights,fixed)
        for seed in seeds:
            fixed_row = next(r for r in endpoints if r['condition']=='pv_fixed' and r['seed']==seed)
            tuned_row = next(r for r in endpoints if r['condition']=='pv_tuned' and r['seed']==seed)
            self.assertEqual(fixed_row['checkpoint'],tuned_row['checkpoint'])

    def test_settings_and_source_identity_are_inherited(self):
        verify_training_source(self.reference)
        args = parser().parse_args([])
        configure(args,self.reference)
        self.assertEqual((args.epochs,args.seeds,args.cca_weights,args.fixed_weight),
                         (100,[17,29,43],[.01,.1,1.],1.))
        smoke = parser().parse_args(['--smoke'])
        configure(smoke,self.reference)
        self.assertEqual((smoke.epochs,smoke.seeds,smoke.train_rounds),(2,[17],1))
        self.assertEqual(smoke.cca_weights,[.01,.1,1.])
        self.assertEqual(self.reference.config['arguments']['epochs'],100)

    def test_only_reporting_changes_are_allowed_in_reference_trainer(self):
        source = 'import torch\ndef train():\n    return 1\ndef report():\n    return "old"\n'
        same = source.replace('"old"','"new"')
        changed = source.replace('return 1','return 2')
        self.assertEqual(executable_source_without_report(source),executable_source_without_report(same))
        self.assertNotEqual(executable_source_without_report(source),executable_source_without_report(changed))

    def test_paired_reporting_handles_aliases_and_mixed_metadata(self):
        # Identical outcomes are fixtures, not actual same-modality performance.
        originals = [r for r in self.reference.comparison_rows() if r['condition']=='B_concat_dcca']
        controls = [dict(r,condition='pv_fixed',origin='test_fixture',selection_kind='fixed') for r in originals]
        rows = originals+controls
        paired = comparisons(rows,self.reference.plans['test'],20)
        self.assertEqual(len(paired),1)
        self.assertEqual(paired[0]['recovery_rate_change']['mean'],0.)
        self.assertEqual(paired[0]['hamming_change']['mean'],0.)
        self.assertTrue(all(r['rescued']==r['lost']==0 for r in paired[0]['paired_success_counts']))
        with self.assertRaises(ValueError): comparisons(rows+[rows[0]],self.reference.plans['test'],20)
        args = parser().parse_args([])
        configure(args,self.reference)
        with tempfile.TemporaryDirectory() as directory:
            write_report(Path(directory),rows,paired,args,1.)
            self.assertTrue((Path(directory)/'comparison.csv').is_file())
            self.assertIn('장정맥+장정맥',(Path(directory)/'REPORT.md').read_text())


if __name__ == '__main__':
    unittest.main()
