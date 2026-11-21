"""Reproduce the independent software evidence and pin accepted implementation.

This script runs small acceptance fixtures, not the scientific experiment.
It is owned by the independent reviewer. It writes acceptance only after the
reviewer has completed the separately documented protocol/code inspection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import unittest

import torch

from encoder_reuse_experiment import APPROVED, SOURCES, source_task_loss
from encoder_reuse_core import digest
from test_encoder_reuse_independent import IndependentActualRunnerGradientChecks


HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actual_gradient_evidence():
    torch.set_num_threads(1)
    fixture = IndependentActualRunnerGradientChecks()
    encoder,libraries,tasks,indices,routes,config = fixture.fixture()
    parameters = tuple(encoder.parameters())
    before = {name:p.detach().clone() for name,p in encoder.named_parameters()}
    loss,_ = source_task_loss(encoder,libraries,tasks,indices,routes,'reuse',config)
    gradients = torch.autograd.grad(loss,parameters,retain_graph=True)
    changed = [(x,y.clone()) for x,y in tasks]
    for (_,y),(_,q) in zip(changed,indices):
        y[q] += 2.
    altered,_ = source_task_loss(encoder,libraries,changed,indices,routes,'reuse',config)
    altered_gradients = torch.autograd.grad(altered,parameters)
    label_sensitivity = float(torch.cat([(a-b).flatten() for a,b in
        zip(gradients,altered_gradients)]).norm())
    optimizer = torch.optim.Adam(parameters,lr=config.encoder_lr)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    records = {}
    for (name,p),gradient in zip(encoder.named_parameters(),gradients):
        records[name] = dict(gradient_norm=float(gradient.norm()),
                            update_norm=float((p.detach()-before[name]).norm()),
                            finite=bool(torch.isfinite(gradient).all()))
    detached,libs,rows,ids,selected,cfg = fixture.fixture()
    detached_before = digest(detached)
    optimizer2 = torch.optim.Adam(detached.parameters(),lr=cfg.encoder_lr)
    negative,_ = source_task_loss(detached,libs,rows,ids,selected,'image_only',cfg)
    optimizer2.zero_grad(); negative.backward(); optimizer2.step()
    result = dict(software_fixture_only=True,actual_runner_loss_function='source_task_loss',
        base_loss_used=False,source_query_loss=float(loss.detach()),route_held_fixed=True,
        encoder_parameters=records,source_label_change_gradient_difference_norm=label_sensitivity,
        detached_control_has_no_encoder_gradient=all(p.grad is None for p in detached.parameters()),
        detached_control_encoder_unchanged=detached_before==digest(detached),
        optimizer_contains_all_encoder_parameters={id(p) for g in optimizer.param_groups for p in g['params']}==
            {id(p) for p in encoder.parameters()})
    assert all(r['finite'] and r['gradient_norm']>0 and r['update_norm']>0 for r in records.values())
    assert label_sensitivity>0 and result['detached_control_has_no_encoder_gradient']
    assert result['detached_control_encoder_unchanged'] and result['optimizer_contains_all_encoder_parameters']
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accept-reviewed-implementation',action='store_true')
    args=parser.parse_args()
    suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_*.py')
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    assert result.wasSuccessful(),'No acceptance with failing tests'
    assert sha(HERE/'ENCODER_REUSE_PROPOSAL.md')==APPROVED
    vendor=json.loads((HERE/'vendor/DSREG_UPSTREAM.json').read_text())['sha256']
    for name,expected in vendor.items():
        assert sha(HERE/'vendor/dsreg'/name)==expected,name
    evidence=actual_gradient_evidence()
    record=dict(accepted=bool(args.accept_reviewed_implementation),
        reviewer='/root/encoder_implementation_auditor',proposal_sha256=APPROVED,
        learner_source_sha256={name:sha(HERE/name) for name in SOURCES},
        implementation_notes_sha256=sha(HERE/'ENCODER_REUSE_IMPLEMENTATION_NOTES.md'),
        independent_test_source_sha256=sha(HERE/'test_encoder_reuse_independent.py'),
        independent_audit_script_sha256=sha(__file__),
        vendor_source_files_verified=len(vendor),tests_run=result.testsRun,
        independent_tests=23,test_failures=len(result.failures),test_errors=len(result.errors),
        actual_encoder_gradient_evidence=evidence,
        full_experiments_run_by_reviewer=False,
        scope='Implementation matches reviewed protocol; scientific outcomes remain unmeasured.',
        pre_run_operationalization='Two of three paired seeds per dataset must jointly pass common+actual accuracy and beat all encoder controls in direction; no weaker primary criterion.',
        checked_areas=['private/public data boundary','exact source/target definitions','estimated width',
            'source autograd and optimizer','blocked and same-outcome controls','loss units and scaling',
            'episodes and deterministic routing','no forward clipping','post-training bases and DSReg',
            'common fresh readout and warm-up reference','actual frozen library','target-only adaptation',
            'query-label invariance','spline/affine/one-call shortcuts','module/coordinate deletion',
            'noise gate','scratch persistence','shuffle interpretation','post-freeze oracle gate',
            'factor grading','macro and per-run decision gates','gradient/optimization diagnostics',
            'provenance','durable failures and completion markers'],
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    filename=HERE/('encoder_reuse_implementation_acceptance.json' if args.accept_reviewed_implementation
                   else 'encoder_reuse_gradient_evidence.json')
    filename.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(accepted=record['accepted'],tests=result.testsRun,
                         encoder_gradient_evidence=evidence,output=str(filename)),indent=2))


if __name__=='__main__':
    main()
