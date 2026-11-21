"""Independent acceptance fixtures, authored outside the learner implementation.

These are small software checks, not scientific training runs. The accepted
full experiment remains gated by the independent implementation audit.
"""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from encoder_reuse_core import (Mechanisms, bank_for, digest, evaluate,
    mechanism_query_loss, quadratic_query_loss, route, target_split, Config,
    fit_probe, fit_scratch)
from encoder_reuse_experiment import CalibratedEncoder, source_task_loss
import encoder_reuse_experiment as runner
from image_dsreg_adapter import DSRegFit
from encoder_reuse_grade import gate_necessity, semantic_audit, shortcut_gate
from image_dsreg_mvp import ImageEncoder
from image_reuse_engine import Program, ProgramBank
from encoder_reuse_data import Renderer, SOURCE_BINDINGS, outcome, polynomial, programs


class IndependentEncoderReuseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(917)
        self.encoder = ImageEncoder(24*24, 3, .5, .2)
        self.library = Mechanisms(191)
        self.images = torch.rand(12, 1, 24, 24)
        self.labels = torch.randn(12, 1)
        self.active = ProgramBank([Program(2, (0, 1, 2), inner=0, outer=1)])
        self.routes = [(self.active, torch.ones(1), [0])]

    def loss(self, *, labels=None, detached=False):
        codes = self.encoder(self.images)
        if detached:
            codes = codes.detach()
        return mechanism_query_loss([self.library], [codes],
            [self.labels if labels is None else labels], self.routes)

    def test_reuse_only_updates_every_encoder_layer(self):
        before = {k: p.detach().clone() for k, p in self.encoder.named_parameters()}
        optimizer = torch.optim.SGD(self.encoder.parameters(), lr=.003)
        optimizer.zero_grad()
        self.loss().backward()
        for name, p in self.encoder.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(float(p.grad.norm()), 1e-10, name)
        optimizer.step()
        for name, p in self.encoder.named_parameters():
            self.assertGreater(float((p.detach()-before[name]).norm()), 1e-10, name)

    def test_detached_reuse_never_updates_encoder(self):
        before = digest(self.encoder)
        optimizer = torch.optim.SGD(self.encoder.parameters(), lr=.003)
        optimizer.zero_grad()
        self.loss(detached=True).backward()
        self.assertTrue(all(p.grad is None for p in self.encoder.parameters()))
        self.assertTrue(any(p.grad is not None for p in self.library.parameters()))
        optimizer.step()
        self.assertEqual(before, digest(self.encoder))

    def test_source_query_labels_change_encoder_gradient_with_fixed_route(self):
        a = torch.autograd.grad(self.loss(), tuple(self.encoder.parameters()))
        labels = self.labels.flip(0)+1.3
        b = torch.autograd.grad(self.loss(labels=labels), tuple(self.encoder.parameters()))
        self.assertGreater(float(torch.cat([(x-y).flatten() for x, y in zip(a, b)]).norm()), 1e-8)
        for x, y in zip(a, b):
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(torch.isfinite(y).all())

    def test_quadratic_control_differentiates_support_and_query_features(self):
        sx = self.encoder(torch.rand(64, 1, 24, 24))
        qx = self.encoder(torch.rand(128, 1, 24, 24))
        sx.retain_grad(); qx.retain_grad()
        loss, _ = quadratic_query_loss(sx, torch.randn(64, 1),
                                      qx, torch.randn(128, 1))
        loss.backward()
        self.assertGreater(float(sx.grad.norm()), 1e-8)
        self.assertGreater(float(qx.grad.norm()), 1e-8)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in self.encoder.parameters()))

    def test_forward_has_no_input_or_intermediate_clipping(self):
        with torch.no_grad():
            self.library.raw_coefficients.zero_()
            self.library.raw_coefficients[:, 3] = 1
        x = torch.tensor([[10., 20., 30.]])
        self.assertAlmostEqual(float(self.library(x, self.active)[0, 0].detach()), 6000., places=2)

    def test_mechanism_bounds_and_nonconstant_norm(self):
        with torch.no_grad():
            self.library.raw_coefficients[:, 0] = 100
            self.library.raw_scale.fill_(100)
            self.library.raw_bias.fill_(-100)
        c = self.library.coefficients
        self.assertTrue(torch.allclose(c[:, 1:].norm(dim=1), torch.ones(2), atol=1e-6))
        self.assertLessEqual(float(c[:, 0].abs().max().detach()), 4.)
        self.assertLessEqual(float(self.library.scale.detach()), math.exp(2.5)+1e-5)
        self.assertLessEqual(float(self.library.bias.abs().detach()), 4.)

    def test_tiny_coefficients_cannot_relax_unit_norm_or_collapse(self):
        with torch.no_grad():
            self.library.raw_coefficients[:, 1:] = 1e-12
        self.assertTrue(torch.allclose(self.library.coefficients[:, 1:].norm(dim=1),
                                       torch.ones(2),atol=1e-6))
        with torch.no_grad():
            self.library.raw_coefficients[:, 1:] = 0
        with self.assertRaises(FloatingPointError):
            _ = self.library.coefficients

    def test_canonical_route_ties_favor_shortest_then_index(self):
        with torch.no_grad():
            self.library.raw_coefficients[:, 0] = 0
        bank = bank_for(3)
        ids, _, losses = route(self.library, bank, torch.zeros(16, 3),
                               torch.zeros(16, 1), count=8)
        self.assertEqual(int(ids[0]), 0)
        self.assertEqual(bank.programs[int(ids[0])].calls, 0)
        prediction = self.library(torch.zeros(16, 3), bank)
        all_losses = prediction.square().mean(0).detach().tolist()
        expected = sorted(range(len(bank.programs)),
            key=lambda k: (all_losses[k], bank.programs[k].calls, k))[:8]
        self.assertEqual(ids.tolist(), expected)

    def test_target_query_labels_do_not_change_routes_predictions_or_weights(self):
        rng = np.random.default_rng(772)
        x = torch.tensor(rng.normal(size=(1024, 3)), dtype=torch.float32)
        y = torch.tensor(rng.normal(size=(1024, 1)), dtype=torch.float32)
        calibration = rng.normal(size=(256, 3)).astype(np.float32)
        support, query = target_split(1024, 418, 0)
        altered = y.clone(); altered[query] += 30
        before = digest(self.library)
        a, ap = evaluate(self.library, [(x, y)], calibration, 418)
        b, bp = evaluate(self.library, [(x, altered)], calibration, 418)
        self.assertEqual(before, digest(self.library))
        self.assertEqual(set(ap), set(bp))
        for key in ap:
            np.testing.assert_array_equal(ap[key], bp[key])
        self.assertEqual(a['test']['32'][0]['support_indices'], support[:32].tolist())
        self.assertEqual(a['test']['128'][0]['support_indices'], support.tolist())
        self.assertEqual(a['test']['32'][0]['query_indices'], query.tolist())
        self.assertEqual(a['test']['128'][0]['query_indices'], query.tolist())
        self.assertFalse(set(support)&set(query))
        for level in ('32', '128'):
            self.assertEqual(a['test'][level][0]['program_index'], b['test'][level][0]['program_index'])
            self.assertEqual(a['test'][level][0]['baseline_programs'], b['test'][level][0]['baseline_programs'])
            self.assertNotEqual(a['test'][level][0]['reuse'], b['test'][level][0]['reuse'])


class IndependentDataSpecificationChecks(unittest.TestCase):
    def test_exact_source_and_target_program_specification(self):
        expected = {
            3: ([(0,1,2),(0,2,1),(1,2,0)], [(0,1,2),(0,2,1),(1,2,0)]),
            4: ([(0,1,2),(0,2,3),(1,3,0)], [(0,1,2),(1,2,3),(0,3,2)]),
            5: ([(0,1,2),(1,3,4),(2,4,0)], [(0,3,4),(1,2,3),(0,2,4)]),
        }
        self.assertEqual(SOURCE_BINDINGS, expected)
        for n, cubic_count in ((3,1),(4,4),(5,10)):
            source, target = programs(n)
            self.assertEqual(len(source), 6)
            self.assertEqual(sum(k == 'product_product' for k, _ in target), cubic_count)
            self.assertEqual(sum(k == 'sum_sum' for k, _ in target), cubic_count)
            self.assertEqual(sum(k == 'sum_product' for k, _ in target), 0 if n == 3 else 6)
            self.assertEqual(sum(k == 'product_sum' for k, _ in target), 0 if n == 3 else 6)
            self.assertFalse(set(polynomial(*p) for p in source)&set(polynomial(*p) for p in target))
            self.assertEqual(len(set(polynomial(*p) for p in target)), len(target))

    def test_renderer_structure_and_norms(self):
        for index, n in enumerate((3,4,5)):
            r = Renderer(n, 731+index)
            self.assertTrue(r.info['distinct_footprints'])
            self.assertGreater(r.info['injectivity_margin'], 0)
            np.testing.assert_allclose(np.linalg.norm(r.a, axis=0), 14.4)
            np.testing.assert_allclose(np.linalg.norm(r.b, axis=0), 1.728)
            np.testing.assert_allclose(np.linalg.norm(r.c, axis=0), 1.152)
            self.assertEqual(r.render(np.zeros((2,n))).shape, (2,1,24,24))

    def test_private_measurement_functions(self):
        z = np.array([[2.,3.,5.]])
        expected = dict(product_product=30., sum_sum=2.5+5/np.sqrt(2),
                        sum_product=11/np.sqrt(2), product_sum=25/np.sqrt(2))
        for kind, value in expected.items():
            self.assertAlmostEqual(float(outcome(z, kind, (0,1,2))[0,0]), value, places=5)


class IndependentActualRunnerGradientChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        torch.manual_seed(229)
        encoder = CalibratedEncoder(3, .5, .2)
        with torch.no_grad():
            encoder.output_mean.copy_(torch.tensor([.1,-.2,.05]))
            encoder.output_std.copy_(torch.tensor([.7,1.2,.9]))
        libraries = torch.nn.ModuleList([Mechanisms(918)])
        config = Config(support=4, query=8)
        tasks = [(torch.rand(12,1,24,24),torch.randn(12,1)) for _ in range(6)]
        indices = [(torch.arange(4),torch.arange(4,12)) for _ in range(6)]
        bank = ProgramBank([Program(2,(0,1,2),inner=0,outer=1)])
        routes = [(bank,torch.ones(1),[0]) for _ in range(6)]
        return encoder,libraries,tasks,indices,routes,config

    def test_actual_runner_reuse_only_updates_every_layer(self):
        encoder,libraries,tasks,indices,routes,config = self.fixture()
        optimizer = torch.optim.Adam(encoder.parameters(),lr=config.encoder_lr)
        optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
        self.assertEqual(optimized,{id(p) for p in encoder.parameters()})
        before = {n:p.detach().clone() for n,p in encoder.named_parameters()}
        loss,_ = source_task_loss(encoder,libraries,tasks,indices,routes,'reuse',config)
        loss.backward()
        for name,p in encoder.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
            self.assertGreater(float(p.grad.norm()),1e-10,name)
        optimizer.step()
        for name,p in encoder.named_parameters():
            self.assertGreater(float((p.detach()-before[name]).norm()),1e-10,name)

    def test_actual_runner_detached_arm_has_no_task_update(self):
        encoder,libraries,tasks,indices,routes,config = self.fixture()
        before = digest(encoder)
        optimizer = torch.optim.Adam(encoder.parameters(),lr=config.encoder_lr)
        loss,_ = source_task_loss(encoder,libraries,tasks,indices,routes,'image_only',config)
        loss.backward(); optimizer.step()
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        self.assertEqual(digest(encoder),before)

    def test_actual_source_query_labels_change_gradient(self):
        encoder,libraries,tasks,indices,routes,config = self.fixture()
        loss,_ = source_task_loss(encoder,libraries,tasks,indices,routes,'reuse',config)
        a = torch.autograd.grad(loss,tuple(encoder.parameters()))
        changed = [(x,y.clone()) for x,y in tasks]
        for (_,y),(_,q) in zip(changed,indices):
            y[q] += 2.
        loss2,_ = source_task_loss(encoder,libraries,changed,indices,routes,'reuse',config)
        b = torch.autograd.grad(loss2,tuple(encoder.parameters()))
        self.assertGreater(float(torch.cat([(u-v).flatten() for u,v in zip(a,b)]).norm()),1e-8)

    def test_actual_quadratic_and_independent_arms_train_encoder(self):
        for arm in ('quadratic','independent'):
            encoder,libraries,tasks,indices,routes,config = self.fixture()
            if arm=='independent':
                libraries = torch.nn.ModuleList([Mechanisms(918+i) for i in range(6)])
            loss,_ = source_task_loss(encoder,libraries,tasks,indices,routes,arm,config)
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                and float(p.grad.norm())>1e-10 for p in encoder.parameters()),arm)


class IndependentProbeAndGradingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_small_fresh_probe_has_no_extra_normalization_and_returns_frozen_head(self):
        g = torch.Generator().manual_seed(724)
        train = [(torch.randn(24,3,generator=g),torch.randn(24,1,generator=g)) for _ in range(6)]
        val = [(torch.randn(24,3,generator=g),torch.randn(24,1,generator=g)) for _ in range(6)]
        snapshot = [(x.clone(),y.clone()) for x,y in train]
        config = Config(probe_steps=2,probe_restarts=1,support=4,query=8)
        model,info = fit_probe(train,val,772,config)
        self.assertFalse(info['feature_normalization_added'])
        self.assertFalse(info['outcome_normalization_added'])
        self.assertEqual(info['config']['probe_steps'],2)
        self.assertEqual(len(info['restarts']),1)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        for (x,y),(a,b) in zip(train,snapshot):
            self.assertTrue(torch.equal(x,a)); self.assertTrue(torch.equal(y,b))

    def test_scratch_uses_inner_support_only_and_saves_replayable_weights(self):
        g = torch.Generator().manual_seed(88)
        x = torch.randn(1024,3,generator=g); y = torch.randn(1024,1,generator=g)
        cal = torch.randn(256,3,generator=g).numpy()
        config = Config(probe_steps=2,probe_restarts=1)
        rows,models = fit_scratch([(x,y)],cal,144,config)
        support,query = target_split(1024,144,0)
        changed = y.clone(); changed[query] += 25
        rows2,models2 = fit_scratch([(x,changed)],cal,144,config)
        for level in (32,128):
            row = rows[str(level)][0]
            self.assertEqual(row['inner_support'],support[:level//2].tolist())
            self.assertEqual(row['inner_query'],support[level//2:level].tolist())
            key = f'{level}_00'
            self.assertEqual(set(models[key]),set(models2[key]))
            for name,value in models[key].items():
                self.assertTrue(torch.equal(value,models2[key][name]),name)
            model = Mechanisms(); model.load_state_dict(models[key]); model.eval().requires_grad_(False)
            ids,_,_ = route(model,bank_for(3),x[support[:level]],y[support[:level]])
            pred = model(x[query],bank_for(3).subset(ids)).detach().numpy()
            observed = float(np.square(pred-y[query].numpy()).mean()/y[query].numpy().var())
            self.assertAlmostEqual(observed,row['scratch']['normalized_mse'],places=6)
            self.assertNotEqual(row['scratch'],rows2[str(level)][0]['scratch'])

    def test_necessity_gates_reject_decorative_calls_and_missing_body(self):
        cubic = dict(kind='product_product',same_body_twice=True,
            remove_repeated_body_increase=.5,remove_other_change=.001)
        mixed = dict(kind='sum_product',both_bodies=True,remove_0_increase=.3,remove_1_increase=.4)
        self.assertTrue(gate_necessity([cubic,mixed])['passed'])
        self.assertFalse(gate_necessity([{**cubic,'same_body_twice':False},mixed])['passed'])
        self.assertFalse(gate_necessity([{**cubic,'remove_other_change':.02},mixed])['passed'])
        self.assertFalse(gate_necessity([cubic,{**mixed,'remove_0_increase':.02}])['passed'])

    def test_affine_physical_cubic_sign_respects_leaf_root_and_matching_signs(self):
        row = dict(task='task_00',program=dict(calls=2,inner=0,outer=0,coordinates=[0,1,2],
            root_sign=-1,leaf_signs=[1,-1,1]),reuse=dict(normalized_mse=.04),
            remove_0=dict(normalized_mse=.6),remove_1=dict(normalized_mse=.04))
        result = dict(test={'128':[row]},library=dict(output_scale=1))
        matches = [dict(coordinate=i,factor=i,slope=s) for i,s in enumerate((-1.,-1.,1.))]
        coefficients = [[0,0,0,1],[0,2**-.5,2**-.5,0]]
        record = semantic_audit(result,[('product_product',[0,1,2])],128,matches,coefficients,True)[0]
        self.assertTrue(record['physical_factor_set_correct'])
        self.assertTrue(record['physical_cubic_sign_correct'])
        self.assertEqual(record['selected_module_names']['0'],'product_like')
        self.assertEqual(record['selected_module_names']['1'],'sum_like')
        false_basis = semantic_audit(result,[('product_product',[0,1,2])],128,matches,coefficients,False)[0]
        self.assertFalse(false_basis['physical_cubic_sign_correct'])
        row['program']['root_sign'] = 1
        negative = semantic_audit(result,[('product_product',[0,1,2])],128,matches,coefficients,True)[0]
        self.assertFalse(negative['physical_cubic_sign_correct'])

    def test_shortcut_gate_rejects_answer_storing_in_one_coordinate(self):
        row = {k:dict(normalized_mse=v) for k,v in dict(reuse=.04,constant=1.,single_affine=.9,
            single_spline=.9,linear=1.,one_call=1.).items()}
        result = dict(test={'128':[row]}); specs=[('product_product',[0,1,2])]
        self.assertTrue(shortcut_gate([result],specs)['passed'])
        row['single_affine']['normalized_mse'] = .03
        self.assertFalse(shortcut_gate([result],specs)['passed'])


class IndependentRunnerPlumbingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def make_fixture(self,root):
        path = Path(root)/'world_0'; path.mkdir()
        torch.manual_seed(164)
        encoder = CalibratedEncoder(3,.5,.2)
        data = {}
        for key,count in (('train_a',24),('train_b',24),('val_a',16),('val_b',16),
                          ('calibration',16),('test',16)):
            data[key] = torch.rand(count,1,24,24).numpy()
        for task in range(6):
            for split in ('train','val'):
                data[f'source_{task:02d}_{split}_images'] = torch.rand(24,1,24,24).numpy()
                data[f'source_{task:02d}_{split}_outcomes'] = torch.randn(24,1).numpy()
        data['target_00_evaluation_images'] = torch.rand(16,1,24,24).numpy()
        data['target_00_evaluation_outcomes'] = torch.randn(16,1).numpy()
        np.savez(path/'observations.npz',**data)
        payload = dict(encoder=encoder.state_dict(),width=3,pixel_mean=.5,pixel_std=.2,
                       seed=0,stage='warmup',encoder_hash=digest(encoder))
        runner.save_torch(path/'warm_seed0.pt',payload)
        return path,encoder

    def test_actual_training_loop_optimizer_receives_reuse_gradient(self):
        config = Config(source_steps=2,support=4,query=8,base_batch=8)
        bank = ProgramBank([Program(2,(0,1,2),inner=0,outer=1)])
        def fixed_routes(*args,**kwargs):
            return [(bank,torch.ones(1),[0]) for _ in range(6)]
        def zero_base(model,a,b,*args):
            value = model(a).sum()*0
            return value,value,value
        with tempfile.TemporaryDirectory() as root:
            path,encoder = self.make_fixture(root)
            before = {n:p.detach().clone() for n,p in encoder.named_parameters()}
            with patch.object(runner,'verify_sources',lambda *args,**kwargs:None), \
                 patch.object(runner,'config_for',lambda *args:config), \
                 patch.object(runner,'choose_routes',fixed_routes), \
                 patch.object(runner,'objective',zero_base):
                runner.train_job(root,'world_0',0,'reuse')
                runner.train_job(root,'world_0',0,'image_only')
            treated,t = runner.load_encoder(path/'reuse_seed0.pt')
            detached,d = runner.load_encoder(path/'image_only_seed0.pt')
            for name,p in treated.named_parameters():
                self.assertGreater(float((p.detach()-before[name]).norm()),1e-10,name)
            for name,p in detached.named_parameters():
                self.assertTrue(torch.equal(p.detach(),before[name]),name)
            self.assertTrue(all(r['task_norm']>0 for r in t['gradient_records']))
            self.assertTrue(all(r['task_norm']==0 for r in d['gradient_records']))
            self.assertEqual(t['fixed_final_step'],2)

    def test_actual_encoding_serializes_each_basis_and_resumes_only_if_complete(self):
        def fake_dsreg(h,x,**kwargs):
            mu = torch.tensor(h.mean(0)); eye = torch.eye(h.shape[1])
            return DSRegFit(eye,mu,eye,eye,-mu,dict(unit_fixture=True))
        with tempfile.TemporaryDirectory() as root:
            path,_ = self.make_fixture(root)
            with patch.object(runner,'verify_sources',lambda *args,**kwargs:None), \
                 patch.object(runner,'fit_from_images',side_effect=fake_dsreg) as fit:
                runner.encode_job(root,'world_0',0,'warm')
                self.assertEqual(fit.call_count,1)
                runner.encode_job(root,'world_0',0,'warm')
                self.assertEqual(fit.call_count,1)
                (path/'warm_seed0_encoding.json').unlink()
                runner.encode_job(root,'world_0',0,'warm')
                self.assertEqual(fit.call_count,2)
            transforms = torch.load(path/'warm_seed0_transforms.pt',weights_only=False)
            self.assertIn('axis_mean',transforms)
            self.assertIn('axis_variance',transforms)
            self.assertIn('dsreg',transforms)
            self.assertIn('mean',transforms['dsreg'])
            with np.load(path/'warm_seed0_codes.npz') as codes:
                for basis in ('training','standardized','whitened','dsreg'):
                    self.assertIn('calibration_'+basis,codes)
                    self.assertIn('test_noisy_'+basis,codes)


if __name__ == '__main__':
    unittest.main()
