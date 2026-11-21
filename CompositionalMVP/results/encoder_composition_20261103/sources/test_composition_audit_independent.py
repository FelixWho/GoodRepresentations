"""Independent acceptance tests; these do not train scientific models."""
from __future__ import annotations

import collections
import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
import torch

import composition_world as private_world
import composition_core as learner
import composition_train as trainer
import composition_grade as grader
import composition_experiment as campaign


def independent_blocks(images):
    h, w = images.shape[-2:]
    return images.astype(np.int64).reshape(-1, h//4, 4, w//4, 4).sum((2, 4))


def independent_value(tree, assignment):
    values = iter(assignment)
    def visit(node):
        if node is None:
            return int(next(values))
        a, b = visit(node[1]), visit(node[2])
        return (a+b if node[0] == 'S' else a*b) % 7
    return visit(tree)


class WorldAcceptance(unittest.TestCase):
    def test_all_renderers_erase_values_and_integer_noise_exactly(self):
        for seed in (911, 912, 913):
            glyphs, fixed = private_world.glyphs(seed)
            self.assertEqual(glyphs.dtype, np.uint8)
            self.assertEqual(len({g.tobytes() for g in glyphs}), 7)
            for tree in private_world.SOURCE:
                n = private_world.leaves(tree)
                assignment = np.random.default_rng(seed+n).integers(0, 7, (29, n), dtype=np.uint8)
                images, _, _ = private_world.render(tree, assignment, glyphs, fixed)
                expected = independent_blocks(images)
                self.assertTrue(np.array_equal(expected, np.broadcast_to(expected[0], expected.shape)))
                self.assertEqual(set(np.unique(expected)), {0, 2048})
                for noise_seed in (43, 99):
                    noisy = private_world.augment(images, np.random.default_rng(noise_seed))
                    self.assertEqual(noisy.dtype, np.uint8)
                    self.assertTrue(np.array_equal(independent_blocks(noisy), expected))
                    self.assertTrue(np.array_equal(noisy[images == 0], images[images == 0]))
                    self.assertGreaterEqual(noisy[images > 0].min(), 56)
                    self.assertLessEqual(noisy.max(), 200)
                    self.assertFalse(np.array_equal(noisy, images))

    def test_five_shapes_and_delimiters_survive_pooling(self):
        glyphs, fixed = private_world.glyphs(911)
        expected = {
            'A': ((1,1),(1,1),(1,1),(1,1)),
            'S': ((1,1),(1,0),(1,1),(1,0)),
            'P': ((1,1),(0,1),(1,1),(0,1)),
            'L': ((1,),(1,),(1,),(0,)),
            'R': ((0,),(1,),(1,),(1,)),
        }
        seen = set()
        for name, rows in expected.items():
            pooled = independent_blocks(fixed[name])[0]
            self.assertTrue(np.array_equal(pooled[1:5]//2048, np.array(rows)))
            self.assertTrue((pooled[[0,5]] == 0).all())
            self.assertTrue((pooled.sum(0) > 0).all())
            seen.add((pooled.shape, pooled.tobytes()))
        self.assertEqual(len(seen), 5)
        self.assertTrue(np.array_equal(independent_blocks(glyphs)[0], independent_blocks(fixed['A'])[0]))

    def test_source_semantics_and_spans_independently(self):
        glyphs, fixed = private_world.glyphs(912)
        for tree in private_world.SOURCE:
            def edges(node):
                if node is None:
                    return
                for child in node[1:]:
                    if child is not None:
                        self.assertNotEqual(child[0], node[0])
                        edges(child)
            edges(tree)
            n = private_world.leaves(tree)
            assignments = np.random.default_rng(n).integers(0,7,(61,n),dtype=np.uint8)
            images, nodes, values = private_world.render(tree, assignments, glyphs, fixed)
            self.assertEqual(len(nodes), 2*n-1)
            self.assertEqual(nodes[-1]['span'], [4, images.shape[-1]-4])
            self.assertTrue(np.array_equal(values[:,-1], [independent_value(tree,a) for a in assignments]))
            for j,node in enumerate(nodes):
                start,end = node['span']
                self.assertEqual(start % 4, 0)
                self.assertEqual(end % 4, 0)
                if node['op'] is None:
                    self.assertEqual(end-start, 8)
                    self.assertTrue(np.array_equal(values[:,j], assignments[:,node['leaf']]))
                else:
                    self.assertLess(node['left'], j)
                    self.assertLess(node['right'], j)
                    self.assertLess(start, nodes[node['left']]['span'][0])
                    self.assertGreater(end, nodes[node['right']]['span'][1])

    def test_target_manifest_complete_unique_and_balanced(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'manifest.json'
            manifest = private_world.target_manifest(path)
            before = path.read_bytes()
            self.assertEqual(manifest, private_world.target_manifest(path))
            self.assertEqual(before, path.read_bytes())
        entries = manifest['targets']
        self.assertEqual(len(entries), 456)
        self.assertEqual(len({x['name'] for x in entries}), 456)
        self.assertFalse(set(manifest['source']) & {x['name'] for x in entries})
        counts = collections.Counter(x['leaves'] for x in entries)
        self.assertEqual(counts, {3:6, 4:36, 5:222, 6:64, 7:64, 8:64})
        for n in (6,7,8):
            self.assertEqual(collections.Counter(x['tree'][0] for x in entries if x['leaves']==n), {'S':32,'P':32})


def audit_batches(count=8):
    glyphs, fixed = private_world.glyphs(911)
    image_groups = []
    labels = []
    for j, tree in enumerate(private_world.SOURCE):
        n = private_world.leaves(tree)
        a = np.random.default_rng(103+j).integers(0,7,(count,n),dtype=np.uint8)
        x, _, values = private_world.render(tree,a,glyphs,fixed,np.random.default_rng(81+j))
        image_groups.append(x)
        labels.append(values[:,-1].astype(np.int64))
    parser = learner.PixelParser.fit([x[0] for x in image_groups])
    out = []
    for j in (0,2,4,6,7):
        x = image_groups[j]
        layout = parser.parse(x[0])
        patches = np.stack([x[:,:,n.span[0]:n.span[1]] for n in layout.nodes if n.op<0],axis=1)
        out.append(learner.RawBatch(layout,patches.reshape(-1,24,8),labels[j],np.ones(count,dtype=np.float32)))
    return parser,out,image_groups


class CoreAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_hard_forward_softmax_jacobian_and_double_backward(self):
        torch.manual_seed(404)
        v = torch.randn(5,7,dtype=torch.float64,requires_grad=True)
        q = torch.randn_like(v)
        direction = torch.randn_like(v)
        p = learner.hard(v)
        self.assertTrue(bool(((p==0)|(p==1)).all()))
        self.assertTrue(bool((p.sum(-1)==1).all()))
        g, = torch.autograd.grad((p*q).sum(),v,create_graph=True)
        s = v.softmax(-1)
        expected = s*(q-(q*s).sum(-1,keepdim=True))
        torch.testing.assert_close(g,expected,rtol=1e-12,atol=1e-12)
        second, = torch.autograd.grad((g*direction).sum(),v)
        reference, = torch.autograd.grad((expected*direction).sum(),v)
        torch.testing.assert_close(second,reference,rtol=1e-12,atol=1e-12)
        self.assertGreater(float(second.norm()),0)
        tie = learner.hard(torch.zeros(3,7))
        self.assertTrue(bool((tie[:,0]==1).all()))

    def test_exact_table_row_and_full_hard_hierarchy(self):
        _, batches, _ = audit_batches()
        model = learner.VisualEncoder(17)
        all_indices = torch.arange(49)
        left = torch.nn.functional.one_hot(all_indices//7,7).float()
        right = torch.nn.functional.one_hot(all_indices%7,7).float()
        for body in model.bodies:
            got = model.compose(left,right,body)
            self.assertTrue(torch.equal(got,body.reshape(49,7)))
        for b in learner.encode_batches(model,batches):
            _, states = model.evaluate(b.states,b.layout,return_states=True)
            self.assertTrue(bool(((states==0)|(states==1)).all()))
            self.assertTrue(bool((states.sum(-1)==1).all()))

    def test_actual_reuse_only_adam_updates_every_reader_layer_and_detach_does_not(self):
        _, batches, _ = audit_batches()
        result = learner.reuse_update_audit(learner.VisualEncoder(17),batches)
        self.assertEqual(result['active']['loss'],result['blocked']['loss'])
        for name, stats in result['active']['parameters'].items():
            self.assertGreater(stats['gradient_norm'],0,name)
            self.assertGreater(stats['update_norm'],0,name)
            self.assertFalse(stats['grad_is_none'],name)
        for name, stats in result['blocked']['parameters'].items():
            if name=='bodies':
                self.assertGreater(stats['gradient_norm'],0,name)
                self.assertGreater(stats['update_norm'],0,name)
            else:
                self.assertTrue(stats['grad_is_none'],name)
                self.assertEqual(stats['gradient_norm'],0,name)
                self.assertEqual(stats['update_norm'],0,name)

    def test_support_updates_retain_nonzero_visual_meta_dependence(self):
        _, batches, _ = audit_batches()
        model = learner.VisualEncoder(29)
        visual = tuple(p for _,p in model.visual_parameters())
        encoded = learner.encode_batches(model,batches)
        full, _ = learner.reuse_loss(model,encoded)
        full_grad = torch.autograd.grad(full,visual)
        encoded = learner.encode_batches(model,batches)
        first, _ = learner.reuse_loss(model,encoded,track_inner=False)
        first_grad = torch.autograd.grad(first,visual)
        differences = [float((a-b).norm()) for a,b in zip(full_grad,first_grad)]
        self.assertGreater(sum(differences),1e-9)
        self.assertTrue(all(np.isfinite(d) for d in differences))

    def test_support_only_visual_path_survives_detached_query_features(self):
        _, batches, _ = audit_batches()
        model = learner.VisualEncoder(17)
        encoded = learner.encode_batches(model,batches)
        _, fast = learner.reuse_loss(model,encoded)
        query = learner.root_loss(model,encoded[-1],fast,detach_visual=True)
        gradient = torch.autograd.grad(query,tuple(p for _,p in model.visual_parameters()))
        self.assertTrue(all(float(g.norm())>0 for g in gradient))

    def test_batch_cache_equals_separate_pixel_cnn_calls(self):
        _, batches, _ = audit_batches()
        model = learner.VisualEncoder(43)
        encoded = learner.encode_batches(model,batches)
        for raw, cached in zip(batches,encoded):
            patches = torch.from_numpy(raw.patches).float().unsqueeze(1)/255
            direct = learner.hard(model.local_logits(patches)).reshape(len(raw.labels),raw.layout.nleaves,7)
            self.assertTrue(torch.equal(direct,cached.states))
            # Gradients may differ at roundoff from batched linear algebra;
            # the deployed semantic forward values must agree exactly.

    def test_internal_patch_noise_preserves_structure_without_mutating_cache(self):
        glyphs, _ = private_world.glyphs(911)
        before = glyphs.copy()
        a = learner.augment_patches(glyphs,np.random.default_rng(99))
        b = learner.augment_patches(glyphs,np.random.default_rng(100))
        self.assertTrue(np.array_equal(before,glyphs))
        self.assertTrue(np.array_equal(independent_blocks(a),independent_blocks(glyphs)))
        self.assertTrue(np.array_equal(independent_blocks(b),independent_blocks(glyphs)))
        self.assertFalse(np.array_equal(a,b))
        self.assertTrue(np.array_equal(a[glyphs==0],glyphs[glyphs==0]))
        self.assertGreaterEqual(a[glyphs>0].min(),56)
        self.assertLessEqual(a.max(),200)

    def test_pixel_parser_spans_all_target_shapes_without_annotations(self):
        parser, _, _ = audit_batches()
        glyphs,fixed = private_world.glyphs(911)
        mapping = {}
        samples = list(private_world.SOURCE)
        for n in (3,4,5,6,7,8):
            all_shapes = private_world.patterns(n)
            samples.extend(all_shapes[j] for j in np.linspace(0,len(all_shapes)-1,min(31,len(all_shapes)),dtype=int))
        for tree in samples:
            a = np.full((1,private_world.leaves(tree)),3,dtype=np.uint8)
            x, truth, _ = private_world.render(tree,a,glyphs,fixed,np.random.default_rng(887))
            predicted = parser.parse(x[0])
            self.assertEqual(len(predicted.nodes),len(truth))
            for node, private in zip(predicted.nodes,truth):
                self.assertEqual(list(node.span),private['span'])
                self.assertEqual(node.left,private['left'])
                self.assertEqual(node.right,private['right'])
                self.assertEqual(node.leaf,private['leaf'])
                self.assertEqual(node.depth,private['depth'])
                if node.op>=0:
                    if node.op in mapping:
                        self.assertEqual(mapping[node.op],private['op'])
                    mapping[node.op] = private['op']
        self.assertEqual(set(mapping.values()),{'S','P'})


class TrainingProtocolAcceptance(unittest.TestCase):
    def test_fixed_approved_config_and_source_only_sampling(self):
        cfg = trainer.Config()
        self.assertEqual((cfg.warm_steps,cfg.main_steps,cfg.final_steps),(1000,3000,250))
        self.assertEqual((cfg.batch,cfg.inner_steps),(64,4))
        self.assertEqual((cfg.lr,cfg.inner_lr,cfg.gradient_clip),(.001,.1,5.))
        class Corpus:
            def batch(self,group_id,count,rng):
                return group_id,count
        corpus = Corpus()
        for step in range(16):
            batches = trainer.training_batches(corpus,np.random.default_rng(step),'main',step,cfg)
            self.assertEqual(batches[-1],(step%8,64))
            self.assertEqual(len(batches),5)
            self.assertTrue(all(i!=step%8 and count==64 for i,count in batches[:-1]))
            self.assertEqual(trainer.training_batches(corpus,np.random.default_rng(step),'warm',step,cfg),[(step%8,64)])
        self.assertEqual(trainer.training_batches(corpus,np.random.default_rng(3),'final',0,cfg),[(j,40) for j in range(8)])


def oracle_record(tree,parser,glyphs,fixed,count=256,seed=404):
    n = private_world.leaves(tree)
    assignments = np.random.default_rng(seed).integers(0,7,(count,n),dtype=np.uint8)
    images,nodes,values = private_world.render(tree,assignments,glyphs,fixed)
    return {'nodes':nodes,'layout':parser.parse(images[0]),'values':values,'codes':values.astype(np.int8),'leaves':n}


class GraderAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser,_,_ = audit_batches()
        cls.glyphs,cls.fixed = private_world.glyphs(911)
        cls.sources = [oracle_record(t,cls.parser,cls.glyphs,cls.fixed,count=256,seed=53+j) for j,t in enumerate(private_world.SOURCE)]
        cls.mapping,_ = grader.fit_op_mapping(cls.sources)
        a,b = np.indices((7,7))
        cls.tables = np.stack([((a+b) if op=='S' else (a*b))%7 for op in cls.mapping]).astype(np.int8)

    def test_missing_predictions_remain_in_semantic_denominators(self):
        acc = grader.Accuracy()
        values = np.tile(np.arange(7),40)
        acc.add(np.full_like(values,-1),values)
        result = acc.result()
        self.assertEqual(result['counts'],[40]*7)
        self.assertEqual(result['correct'],[0]*7)
        self.assertTrue(result['coverage'])
        self.assertEqual(result['accuracy'],0)
        sparse = grader.Accuracy()
        sparse.add([0,1],[0,1])
        self.assertFalse(sparse.result()['coverage'])
        malformed = self.sources[0].copy()
        malformed['layout'] = None
        self.assertTrue((grader.evaluate_codes(malformed,self.tables,self.mapping)==-1).all())

    def test_global_semantic_mapping_and_conjugated_tables(self):
        rho = np.array([3,0,6,1,5,2,4])
        inverse = np.argsort(rho)
        changed = [dict(r,codes=rho[r['codes']]) for r in self.sources]
        pi,_ = grader.fit_mapping(changed)
        self.assertTrue(np.array_equal(pi,inverse))
        tables = rho[self.tables[:,inverse[:,None],inverse[None,:]]]
        scores = grader.table_scores(tables,pi,self.mapping)
        self.assertEqual([r['correct'] for r in scores['bodies']],[49,49])
        self.assertTrue(scores['pass_all'])
        self.assertFalse(grader.table_scores(np.zeros_like(self.tables),pi,self.mapping)['pass_all'])

    def test_replacement_values_and_eligibility_match_exhaustive_independent_algebra(self):
        for tree in private_world.SOURCE[:2]:
            n = private_world.leaves(tree)
            assignments = private_world.assignments_from_ids(np.arange(7**n),n)
            _,nodes,original = private_world.render(tree,assignments,self.glyphs,self.fixed)
            for op in ('S','P'):
                for rule in (0,3,'left','right'):
                    expected = []
                    for row in assignments:
                        it = iter(map(int,row));postorder = []
                        def visit(t):
                            if t is None:
                                result = next(it)
                            else:
                                a,b = visit(t[1]),visit(t[2])
                                if t[0]==op:
                                    result = rule if isinstance(rule,int) else a if rule=='left' else b
                                else:
                                    result = (a+b if t[0]=='S' else a*b)%7
                            postorder.append(result)
                            return result
                        visit(tree)
                        expected.append(postorder)
                    expected = np.asarray(expected)
                    self.assertTrue(np.array_equal(grader.replacement_values(nodes,original,op,rule),expected))
                    eligible = np.zeros(7,dtype=bool)
                    for j,node in enumerate(nodes):
                        if node['op'] is not None:
                            eligible[original[original[:,j]!=expected[:,j],j]] = True
                    self.assertTrue(np.array_equal(grader.eligible_values(nodes,op,rule),eligible))

    def test_necessity_candidate_outcome_errors_are_invariant_to_transported_code_names(self):
        targets = [oracle_record(private_world.patterns(n)[-1],self.parser,self.glyphs,self.fixed,count=256,seed=921+n) for n in (3,6)]
        base = grader.necessity_assay(self.sources,targets,self.tables,np.arange(7),self.mapping,np.arange(7))
        rho = np.array([3,0,6,1,5,2,4]);inverse = np.argsort(rho)
        renamed_sources = [dict(r,codes=rho[r['codes']]) for r in self.sources]
        renamed_targets = [dict(r,codes=rho[r['codes']]) for r in targets]
        renamed_tables = rho[self.tables[:,inverse[:,None],inverse[None,:]]]
        changed = grader.necessity_assay(renamed_sources,renamed_targets,renamed_tables,inverse,self.mapping,inverse)
        for a,b in zip(base['bodies'],changed['bodies']):
            original = np.asarray(a['candidate_source_errors'])
            renamed = np.asarray(b['candidate_source_errors'])
            np.testing.assert_allclose(original[:7],renamed[rho],rtol=0,atol=1e-14)
            np.testing.assert_allclose(original[7:],renamed[7:],rtol=0,atol=1e-14)


class AggregationAcceptance(unittest.TestCase):
    def fixture(self,folder,mode):
        index = collections.Counter()
        for job in campaign.jobs(folder):
            condition = job['condition']
            j = index[condition];index[condition] += 1
            passing = j<8 and condition==('reuse' if mode=='update_sets' else 'ordinary')
            active = condition=='reuse' and (j!=7 if mode=='update_sets' else True)
            score = .98 if condition==('reuse' if mode=='update_sets' else 'ordinary') else .2
            scores = {f'{s}/compound':{'accuracy':score} for s in ('small','6','7','8')}
            scores.update({'small/leaf':{'accuracy':score},'8/root_outcome':{'accuracy':score}})
            result = {'synthetic_test_fixture':True,'pass_all':passing,'gates':{'synthetic':passing},
                      'semantic':{'scores':scores},'source_root_training':[score]*8,
                      'tables':{'bodies':[{'correct':49},{'correct':49}]},
                      'donor':{'parent':{'fixture':{'accuracy':score}},'root':{'fixture':{'accuracy':score}}},
                      'actual_reuse_visual_update_observed':active}
            run = Path(job['run']);run.mkdir(parents=True)
            (run/'grading.json').write_text(json.dumps(result))
            (run/'training_complete.json').write_text(json.dumps({'elapsed_seconds':1.}))

    def test_update_evidence_must_belong_to_the_passing_reuse_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            self.fixture(folder,'update_sets')
            result = campaign.report(folder)
            self.assertEqual(result['conditions']['reuse']['passing_runs'],8)
            self.assertEqual(result['conditions']['reuse']['observed_active_reuse_updates'],8)
            self.assertTrue(result['conditions']['reuse']['robust_positive'])
            self.assertFalse(result['incremental_objective_benefit'])

    def test_ordinary_structural_success_survives_reuse_failure_in_report(self):
        with tempfile.TemporaryDirectory() as folder:
            self.fixture(folder,'ordinary_success')
            result = campaign.report(folder)
            self.assertFalse(result['structural_positive'])
            self.assertTrue(result['any_condition_structural_positive'])
            self.assertTrue(result['conditions']['ordinary']['robust_positive'])
            text = (Path(folder)/'REPORT.md').read_text()
            self.assertIn('Other conditions meeting the robust structural criterion: Ordinary root prediction',text)
            self.assertNotIn('This campaign does not establish learned reusable compound representations',text)


if __name__ == '__main__':
    unittest.main()
