"""Tests of the grader, including an explicit learned-model-independent oracle.

Oracle knowledge is confined to tests; no such inverse enters scientific models.
"""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
import torch

from matryoshka_data import (FAMILIES,SPEC,generate,heldout,semantic_values,
    _orthogonal_basis,_object_basis,stable_seed)
from matryoshka_evaluate import (Evaluator,Probe,fit_from_moments,mappings,
    node_mapping,NAMES,STRATA,quartet_masks,truth_for,expected_gates,evaluate_checkpoint,
    project_l1_rows)


class OracleModel(torch.nn.Module):
    recursive=True
    def __init__(self,mean,std,duplicate=False):
        super().__init__()
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32))
        basis=_orthogonal_basis('mixed_image')
        bounds=np.r_[np.ones(12),np.full(7,1.25),np.full(4,.3)]
        self.register_buffer('basis',torch.tensor(basis,dtype=torch.float32))
        self.denominator=float(np.max(np.abs(basis)@bounds))
        self.duplicate=duplicate

    def base(self,x,width=64,eta=0.,**kwargs):
        raw=x*self.std+self.mean
        features=((raw-.5)*(self.denominator/.45))@self.basis
        out=torch.zeros(len(x),16,width,device=x.device,dtype=x.dtype)
        if self.duplicate:
            content=torch.cat((features[:,:8],features[:,12:19]/1.25),dim=1)
            out[:,:,:min(width,15)]=content[:,None,:min(width,15)]
        else:
            out[:,:12,0]=features[:,:12]
        return out

    def compose(self,u,v,node=1,noise=None,eta=.05,mode='full',anchors=None,**kwargs):
        def cell(a,b):
            if self.duplicate:return .5*(a+b)
            out=torch.zeros_like(a)
            out[...,0]=a[...,0]*b[...,0]
            return out
        raw=(cell(u,anchors[1].expand_as(v))+cell(anchors[0].expand_as(u),v)-cell(anchors[0].expand_as(u),anchors[1].expand_as(v))
             if mode=='anchored' else cell(u,v))
        return (raw+(torch.zeros_like(raw) if noise is None else noise))/(1+eta)


def oracle_engine(duplicate=False, families=4,repeats=4,contexts=2,width=16):
    data=generate('mixed_image','train',256)
    mean=data.x.mean(axis=0)
    std=np.maximum(data.x.std(axis=0),.05)
    model=OracleModel(mean,std,duplicate)
    engine=Evaluator(model,'mixed_image',mean,std,width=width,repeats=repeats,
                     contexts=contexts,families=families,bootstrap=100,batch_size=64)
    engine.calibrate((128,128,128))
    return engine


class DataEvalTests(unittest.TestCase):
    def test_worlds_support_ranges_and_count(self):
        for family in FAMILIES:
            seen=set()
            for split in ('train','primitive_fit','assignment','compound_fit','new_combinations','contexts','larger_count'):
                data=generate(family,split,64)
                self.assertTrue(np.isfinite(data.x).all())
                self.assertGreaterEqual(float(data.x.min()),0.)
                self.assertLessEqual(float(data.x.max()),1.)
                if split=='new_combinations':self.assertTrue(heldout(data.factors).all())
                else:self.assertFalse(heldout(data.factors).any())
                if split=='larger_count':self.assertTrue((data.counts==12).all())
                for a,c in zip(data.factors,data.counts):
                    identity=(tuple(a),int(c))
                    self.assertNotIn(identity,seen)
                    seen.add(identity)
                    self.assertTrue((a[c:]==0).all())
            for name in NAMES:
                for mask in quartet_masks(name):
                    a=data.factors.copy()
                    for i in range(8):
                        if mask&(1<<i):a[:,i]*=-1
                    np.testing.assert_array_equal(heldout(a),heldout(data.factors))
        self.assertEqual(np.linalg.matrix_rank(_object_basis()),23)
        for family in ('mixed_image','nonlinear_vector','additive_image'):
            basis=_orthogonal_basis(family)
            np.testing.assert_allclose(basis.T@basis,np.eye(basis.shape[1]),atol=1e-10)

    def test_source_assignment_inventory(self):
        inventory=mappings()
        self.assertEqual(len(inventory),256)
        for assignment in inventory:
            nodes=node_mapping(assignment)
            self.assertIn(nodes['G'],(2,3))
            self.assertEqual(nodes['A']//2,nodes['P'])
            self.assertEqual(nodes['C1']//2,nodes['C'])
            self.assertEqual(nodes['P']//2,nodes['G'])

    def test_constrained_probe_and_raw_units(self):
        rng=np.random.default_rng(77)
        x=rng.normal(size=(2000,8))
        y=7.+3.*x[:,0]-2.*x[:,1]
        mean,std=y.mean(),y.std()
        xx=np.column_stack((x,np.ones(len(x))))
        fit=fit_from_moments(xx.T@xx/len(x),xx.T@((y-mean)/std)/len(x),mean,std)[0]
        self.assertLess(fit.kkt_residual,1e-7)
        self.assertLessEqual(abs(fit.weight).sum(),10.+1e-9)
        self.assertLess(np.mean((fit.predict(x)-y)**2),.0001)
        # An active constraint is truly optimized, not one-shot-clipped OLS.
        extreme=fit_from_moments(xx.T@xx/len(x),xx.T@(30*x[:,0]+20*x[:,1])/len(x),0.,1.)[0]
        self.assertLessEqual(abs(extreme.weight).sum(),10.+1e-9)
        self.assertLess(extreme.kkt_residual,1e-7)

    def test_exact_cached_reader_matches_actual_model(self):
        from matryoshka_core import make_model
        model=make_model(3072,'nested',seed=7)
        batch=generate('mixed_image','new_combinations',3)
        mean=np.zeros(3072,dtype=np.float32);std=np.ones(3072,dtype=np.float32)
        engine=Evaluator(model,'mixed_image',mean,std,width=8,repeats=2,contexts=2,families=2,bootstrap=10)
        cached=engine._encode_chunk(batch.x,list(range(1,32)),('exact',0))
        bank=engine._noise((2,3,32,8),('exact',0))
        for rep in range(2):
            actual=model.encode(torch.tensor(batch.x),width=8,noise=bank[rep],eta=.05,return_nodes=True)
            for node in actual:
                torch.testing.assert_close(cached[node][rep],actual[node],atol=1e-6,rtol=0)

    def test_leaf_only_encoding_matches_full_without_merges(self):
        from matryoshka_core import make_model
        model=make_model(3072,'nested',seed=19)
        batch=generate('mixed_image','contexts',5)
        engine=Evaluator(model,'mixed_image',np.zeros(3072,np.float32),np.ones(3072,np.float32),
                         width=16,repeats=2,contexts=2,families=2,bootstrap=10)
        full=engine._encode_chunk(batch.x,list(range(1,32)),('same-leaf-stream',0))
        with patch.object(model,'compose',wraps=model.compose) as compose:
            subset=engine._encode_chunk(batch.x,[16,19,31],('same-leaf-stream',0))
        compose.assert_not_called()
        for leaf in subset:
            torch.testing.assert_close(subset[leaf],full[leaf],atol=0,rtol=0)

    def test_positive_and_duplicate_shortcuts(self):
        positive=oracle_engine(families=4)
        result=positive.assess()
        self.assertFalse(result['coverage_complete'])  # Reduced unit fixture cannot become a campaign pass.
        metrics=result['metrics']
        for stratum in STRATA:
            for name in NAMES:
                self.assertLess(metrics[f'{stratum}/local_interaction/{name}/numerator']['mean'],.20)
                self.assertLess(abs(metrics[f'{stratum}/local_anchored/{name}/aligned_numerator']['mean']),1e-5)
            for kind in ('native','built'):
                for name in ('A','B','P','C'):
                    self.assertLess(metrics[f'{stratum}/consumed_interaction/{kind}/{name}/numerator']['mean'],.25)
        negative=oracle_engine(duplicate=True,families=4)
        bad=negative.assess()
        self.assertFalse(bad['composition_pass'])
        for stratum in STRATA:
            for name in NAMES:
                self.assertAlmostEqual(bad['metrics'][f'{stratum}/local_interaction/{name}/numerator']['mean'],1.,places=5)

    def test_multiple_chunks_metric_contract(self):
        engine=oracle_engine(families=64,repeats=2,contexts=2,width=8)
        batch=generate('mixed_image','new_combinations',64)
        for start in (0,32):
            from matryoshka_data import ObservationBatch
            piece=ObservationBatch(batch.x[start:start+32],batch.factors[start:start+32],batch.counts[start:start+32],batch.nuisance[start:start+32])
            engine._assess_chunk(piece,'new_combinations',start)
        result=engine.finalize()
        self.assertTrue(all(m['families']==64 for m in result['metrics'].values()))

    def test_missing_or_reduced_assays_never_pass(self):
        mean=np.zeros(3072,np.float32);std=np.ones(3072,np.float32)
        engine=Evaluator(OracleModel(mean,std),'mixed_image',mean,std,64,repeats=16,
                         contexts=8,families=256,bootstrap=20,batch_size=128)
        self.assertFalse(engine.finalize()['composition_pass'])
        # Fabricated metric bookkeeping isolates the coverage validator, not science.
        for key,(threshold,direction) in expected_gates().items():
            engine._record(key,np.full(256,1. if direction=='lower' else 0.),threshold,direction)
            if key.endswith('/numerator') or key.endswith('/aligned_numerator'):
                denominator=key.rsplit('/',1)[0]+'/denominator'
                if denominator not in engine.records:engine._record(denominator,np.ones(256),None)
                engine.records[key]['ratio_denominator']=denominator
        engine.calibration_completed=True
        engine.calibration_sizes=(4096,2048,4096)
        self.assertTrue(engine.finalize()['composition_pass'])
        engine.calibration_sizes=(128,128,128)
        self.assertFalse(engine.finalize()['composition_pass'])
        engine.calibration_sizes=(4096,2048,4096)
        saved=engine.records.pop('contexts/native/C1')
        self.assertFalse(engine.finalize()['composition_pass'])
        engine.records['contexts/native/C1']=saved
        for key in list(engine.records):
            if key.startswith('larger_count/'):del engine.records[key]
        self.assertFalse(engine.finalize()['composition_pass'])

    def test_noise_prefix_streams(self):
        engine=oracle_engine(families=2)
        full=engine._noise((4,3,32,64),'same')
        short=engine._noise((4,3,32,8),'same')
        torch.testing.assert_close(full[...,:8],short,atol=0,rtol=0)

    def test_checkpoint_wrapper_includes_primary_reconstruction_scope(self):
        class FakeEvaluator:
            def __init__(self,model,family,mean,std,width,device):self.width=width
            def calibrate(self):return {'width':self.width}
            def assess(self):return {'composition_pass':False}
            def native_diagnostics(self,eta=None):
                return {'width':self.width,'eta':.05 if eta is None else eta,
                        'metrics':{'new_combinations/reconstruction':{'mean':.4},
                                   'new_combinations/constant_reconstruction':{'mean':1.}}}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'checkpoint.pt'
            checkpoint.write_bytes(b'wrapper-only-fixture')
            payload={'family':'mixed_image','condition':'nested','seed':0,'step':50000,
                     'manifest_sha256':'fixture'}
            with patch('matryoshka_core.load_model',return_value=(None,payload)), patch('matryoshka_evaluate.Evaluator',FakeEvaluator):
                result=evaluate_checkpoint(checkpoint,np.zeros(1),np.ones(1))
                self.assertEqual(result['primary_native_diagnostics']['width'],64)
                self.assertEqual(result['primary_native_diagnostics']['eta'],.05)
                self.assertIn('new_combinations/reconstruction',result['primary_native_diagnostics']['metrics'])
                self.assertIn('new_combinations/constant_reconstruction',result['primary_native_diagnostics']['metrics'])
                self.assertEqual(set(result['secondary_native_budgets']),{'8','16','32'})
                self.assertEqual(set(result['noise_native_diagnostics']),{'0.0','0.025','0.1'})

    def test_direct_probes_use_separate_source_splits(self):
        class DirectFixture(torch.nn.Module):
            recursive=False
        engine=Evaluator(DirectFixture(),'mixed_image',np.zeros(3072,np.float32),
                         np.ones(3072,np.float32),width=8,repeats=2,contexts=2,
                         families=2,bootstrap=10)
        fitted=[]
        def fit(batch,node_targets,key):
            fitted.append((len(batch),node_targets[1].shape[1],key))
            count=node_targets[1].shape[1]
            return {1:[Probe(np.zeros(8),0.,0.,1.,0.) for _ in range(count)]},{}
        with patch.object(engine,'fit_probes',side_effect=fit), patch('matryoshka_evaluate.generate',wraps=generate) as generated:
            metadata=engine.calibrate((8,4,10))
        self.assertEqual(fitted,[(8,8,'direct-primitive-fit'),(10,7,'direct-compound-fit')])
        self.assertEqual([call.args[1] for call in generated.call_args_list],['primitive_fit','compound_fit'])
        self.assertEqual(len(engine.direct_probes),15)
        self.assertEqual(metadata['probe_sources'],{'primitive_fit':8,'compound_fit':10,'assignment':'not applicable'})

    def test_actual_ill_conditioned_probe_needs_more_iterations(self):
        fixture=Path(__file__).parent/'fixtures/matryoshka_probe_solver_20261104/moments.npz'
        with np.load(fixture) as data:
            gram=data['gram'].copy();cross=data['cross'].reshape(len(gram),-1)
            mean=data['target_mean'];std=data['target_std'];ridge=float(data['ridge'])
        penalized=gram.copy();penalized[:-1,:-1]+=ridge*np.eye(len(gram)-1)
        lipschitz=float(np.linalg.eigvalsh(penalized)[-1])
        def project(w):
            return np.concatenate((project_l1_rows(w[:,:-1]),np.clip(w[:,-1:],-5.,5.)),axis=1)
        # Replay the original cap verbatim on captured source-only moments.
        old=project(np.linalg.solve(penalized,cross).T)
        y=old.copy();momentum=1.;old_residual=np.inf
        for iteration in range(20000):
            new=project(y-(y@penalized-cross.T)/lipschitz)
            tm=(1.+np.sqrt(1.+4.*momentum*momentum))/2.
            y=new+((momentum-1.)/tm)*(new-old)
            old,momentum=new,tm
            if iteration%20==0:
                old_residual=float(np.max(np.abs(old-project(old-(old@penalized-cross.T)/lipschitz)))*lipschitz)
                if old_residual<1e-8:break
        self.assertGreaterEqual(old_residual,1e-7)
        fitted=fit_from_moments(gram,cross,mean,std,ridge)[0]
        current=np.r_[fitted.weight,fitted.bias][None,:]
        residual=float(np.max(np.abs(current-project(current-(current@penalized-cross.T)/lipschitz)))*lipschitz)
        self.assertLess(residual,1e-8)
        self.assertAlmostEqual(fitted.kkt_residual,residual,places=15)
        self.assertLessEqual(np.abs(fitted.weight).sum(),10.+1e-10)
        self.assertLessEqual(abs(fitted.bias),5.)
        objective=lambda w:float((w@penalized*w).sum()-2*(w*cross.T).sum())
        self.assertLessEqual(objective(current),objective(old)+1e-10)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
