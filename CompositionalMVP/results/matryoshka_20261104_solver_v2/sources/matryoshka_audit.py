"""Independent small software fixtures for the approved Matryoshka learner.

This script never runs the scientific campaign. Gradient evidence compares
actual projected AdamW updates with a matched zero-gradient control, so weight
decay cannot masquerade as learning. Full acceptance additionally requires the
reviewer's completed data/evaluator/runner inspection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import tempfile
import subprocess
import sys
import re

import torch
import numpy as np
from torch.nn import functional as F

from matryoshka_core import make_model, noise_bank, project_l1_rows


HERE = Path(__file__).resolve().parent
APPROVED = "3fdd1acdde6015a0133cae9524e74aa1495a60815606b679c64497f29d7c8ecc"
MANUAL_REVIEW_COMPLETE = True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm(values):
    values = list(values)
    if not values:
        return 0.0
    return float(torch.stack([v.detach().cpu().double().square().sum() for v in values]).sum().sqrt())


def assert_close(actual, expected, tolerance=1e-6):
    error = float((actual.detach() - expected.detach()).abs().max())
    assert error <= tolerance, (error, tolerance)
    return error


def projection_checks(device):
    generator = torch.Generator().manual_seed(321)
    x = torch.randn(80, 23, generator=generator).to(device)
    x[:10] *= 0.001
    result = {}
    for radius in (1.0, 10.0):
        y = project_l1_rows(x, radius)
        assert float(y.abs().sum(-1).max()) <= radius + 2e-5
        assert_close(project_l1_rows(y, radius), y)
        inside = x.abs().sum(-1) <= radius
        assert_close(y[inside], x[inside])
        assert bool(((x * y) >= 0).all())
        kkt_error = 0.0
        for original, projected in zip(x[~inside], y[~inside]):
            active = projected.abs() > 1e-7
            thresholds = original.abs()[active] - projected.abs()[active]
            threshold = thresholds.mean()
            kkt_error = max(kkt_error, float((thresholds - threshold).abs().max()))
            if bool((~active).any()):
                assert float(original.abs()[~active].max()) <= float(threshold) + 2e-6
            assert abs(float(projected.abs().sum()) - radius) < 2e-5
        assert kkt_error < 2e-6
        result[str(radius)] = {"kkt_error": kkt_error, "idempotent": True}
    return result


def architecture_checks(device):
    model = make_model(96, "nested", 19, device=device)
    generator = torch.Generator().manual_seed(761)
    x = torch.randn(7, 96, generator=generator).to(device)
    bank = noise_bank(7, seed=389, device=device)
    with torch.no_grad():
        nodes = model.encode(x, noise=bank, return_nodes=True)
        assert sorted(nodes) == list(range(1, 32))
        assert len(model.cells) == 1
        assert len({id(model.cell_for_node(node)) for node in range(1, 16)}) == 1
        assert sum(p.numel() for p in model.cells[0].parameters()) == 38016
        prefixes = {}
        for width in (8, 16, 32, 64):
            truncated = model.encode(x, width=width, noise=bank, return_nodes=True)
            errors = [assert_close(truncated[node], nodes[node][:, :width]) for node in range(1, 32)]
            prefixes[str(width)] = max(errors)
        assert max(float(z.abs().max()) for z in nodes.values()) <= 1 + 1e-6
        cell = model.cells[0]
        assert all(p.ndim != 4 for p in cell.parameters())
        assert cell.linear.numel() == 2 * 2080
        assert cell.products.numel() == 2 * 8 * 2080
        for width in (8, 16, 32, 64):
            assert not bool(torch.triu(cell._dense_linear(width), diagonal=1).any())
            assert not bool(torch.triu(cell._dense_products(width), diagonal=1).any())
        u0, u1, v0, v1 = [torch.rand(9, 64, device=device) * 2 - 1 for _ in range(4)]
        midpoint_u = assert_close(cell((u0 + u1) / 2, v0), (cell(u0, v0) + cell(u1, v0)) / 2)
        midpoint_v = assert_close(cell(u0, (v0 + v1) / 2), (cell(u0, v0) + cell(u0, v1)) / 2)
        cross = cell(u1, v1) - cell(u1, v0) - cell(u0, v1) + cell(u0, v0)
        # Independently derive the four-way effect from the bilinear coefficients.
        products = cell._dense_products(64)
        pu = torch.einsum("bi,rji->bjr", u1-u0, products[0])
        qv = torch.einsum("bi,rji->bjr", v1-v0, products[1])
        analytic = (pu * qv * cell.mix).sum(-1)
        cross_error = assert_close(cross, analytic)
        assert float(cross.norm()) > 0
        additive_cross = cell(u1, v1, mode="additive") - cell(u1, v0, mode="additive") - cell(u0, v1, mode="additive") + cell(u0, v0, mode="additive")
        additive_error = assert_close(additive_cross, torch.zeros_like(additive_cross))
        noise = torch.rand_like(u0) * 0.1 - 0.05
        anchors = (u0.mean(0), v0.mean(0))
        outputs = [model.compose(u, v, noise=noise, mode="anchored", anchors=anchors) for u, v in ((u0,v0),(u0,v1),(u1,v0),(u1,v1))]
        anchored = outputs[3] - outputs[2] - outputs[1] + outputs[0]
        anchored_error = assert_close(anchored, torch.zeros_like(anchored))
        supplied_loss, _ = model.loss(x, noise=bank)
        manual = torch.stack([F.mse_loss(F.linear(nodes[1][:,:m], model.head.weight[:,:m], model.head.bias), x) for m in (8,16,32,64)]).mean()
        loss_error = assert_close(supplied_loss, manual)
    base = model.base(x, noise=bank).detach().requires_grad_(True)
    root = model.encode_from_base(base, noise=bank)
    short = F.mse_loss(F.linear(root[:, :8], model.head.weight[:, :8], model.head.bias), x)
    gradient = torch.autograd.grad(short, base)[0]
    assert float(gradient[..., 8:].abs().max()) == 0.0
    assert float(gradient[..., :8].norm()) > 0
    # Exercise actual projection, not just already feasible initialization.
    with torch.no_grad():
        for p in model.cells[0].parameters():
            p.mul_(7)
        model.head.weight.mul_(100)
        model.head.bias.fill_(9)
    projection = model.project_(record=True)
    norms = model.norm_report()
    assert norms["cells"][0]["combined_row_l1_max"] <= 1.000002
    assert norms["cells"][0]["product_row_l1_max"] <= 1.000002
    assert norms["head_row_l1_max"] <= 10.00002
    assert norms["head_bias_abs_max"] <= 5
    assert max(float(z.detach().abs().max()) for z in model.encode(x, noise=bank, return_nodes=True).values()) <= 1.000002
    conditions = {}
    for name in ("additive", "untied_width", "untied_params", "direct"):
        control = make_model(96, name, 19, device=device)
        counts = [sum(p.numel() for p in c.parameters()) for c in control.cells]
        if name == "additive":
            assert control.cells[0].products is None and control.cells[0].mix is None
            assert counts == [4224]
        if name == "untied_width":
            assert counts == [38016] * 4
        if name == "untied_params":
            assert counts == [12672, 8448, 8448, 8448] and sum(counts) == 38016
        if name.startswith("untied"):
            assert [control.cell_for_node(n).rank for n in (8,4,2,1)] == ([8]*4 if name == "untied_width" else [2,1,1,1])
        if name == "direct":
            assert not control.recursive and not len(control.cells)
        conditions[name] = {"cell_parameters":counts, "all_parameters":sum(p.numel() for p in control.parameters())}
    one_child = make_model(96,"one_child",19,device=device)
    with torch.no_grad():
        one_left = one_child.compose(u0,v0,noise=noise)
        one_right = one_child.compose(u0,v1,noise=noise)
        one_anchored = one_child.compose(u0,v1,noise=noise,mode="anchored",anchors=anchors)
        right_influence = assert_close(one_left,one_right,0.0)
        anchored_one_error = assert_close(one_left,one_anchored)
    return {"genuine_prefix_max_abs_error":prefixes,
            "midpoint_error_u":midpoint_u,"midpoint_error_v":midpoint_v,
            "analytic_cross_effect_error":cross_error,
            "cached_additive_cross_effect_error":additive_error,
            "cached_anchored_cross_effect_error":anchored_error,
            "actual_loss_vs_manual_four_prefix_average_error":loss_error,
            "omitted_base_coordinate_gradient_max":float(gradient[...,8:].abs().max()),
            "active_base_coordinate_gradient_norm":float(gradient[...,:8].norm()),
            "post_projection_constraints":norms,"projection_change":projection,
            "controls":conditions,"one_child_right_influence":right_influence,
            "one_child_anchored_matches_effective_cell_error":anchored_one_error}


def gradient_update_evidence(device):
    records = {}
    for case in ("nested", "short_prefix", "detach_base", "freeze_cell", "detach_root", "product_contribution"):
        model = make_model(96, "nested", 17, device=device)
        x = torch.randn(6, 96, generator=torch.Generator().manual_seed(347)).to(device)
        if case == "freeze_cell":
            for p in model.cells.parameters():
                p.requires_grad_(False)
        before = {n:p.detach().clone() for n,p in model.named_parameters()}
        decay_control = copy.deepcopy(model)
        kwargs = {"noise_seed":100}
        if case == "short_prefix":
            kwargs["widths"] = (8,)
        if case == "detach_base":
            kwargs["detach_base"] = True
        if case == "detach_root":
            kwargs["detach_root"] = True
        loss, _ = model.loss(x, **kwargs)
        forward_discrepancy = None
        if case == "product_contribution":
            stopped, _ = model.loss(x, noise_seed=100, mode="linear_grad")
            forward_discrepancy = assert_close(loss, stopped, 0.0)
            # The forward values match, but their gradient difference is the
            # genuine nested-loss contribution along paths involving products.
            loss = loss - stopped
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
        zero_optimizer = torch.optim.AdamW(decay_control.parameters(), lr=.0003, weight_decay=.01)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients = {n:None if p.grad is None else p.grad.detach().clone() for n,p in model.named_parameters()}
        for name, parameter in decay_control.named_parameters():
            parameter.grad = None if gradients[name] is None else torch.zeros_like(parameter)
        optimizer.step()
        model.project_()
        zero_optimizer.step()
        decay_control.project_()
        zero_after = dict(decay_control.named_parameters())
        reader_parameters = {
            name:{"gradient_norm":0.0 if gradients[name] is None else norm([gradients[name]]),
                  "change_beyond_zero_gradient_decay_control":norm([parameter-zero_after[name]])}
            for name,parameter in model.named_parameters() if name.startswith("reader.")
        }
        blocks = {}
        for prefix in ("reader.", "cells.", "head."):
            chosen = [(n,p) for n,p in model.named_parameters() if n.startswith(prefix)]
            blocks[prefix.rstrip(".")] = {
                "gradient_norm":norm(gradients[n] for n,p in chosen if gradients[n] is not None),
                "post_projection_change_norm":norm(p-before[n] for n,p in chosen),
                "change_beyond_zero_gradient_decay_control":norm(p-zero_after[n] for n,p in chosen),
                "parameters_with_gradients":sum(gradients[n] is not None for n,p in chosen),
                "finite":all(gradients[n] is None or bool(torch.isfinite(gradients[n]).all()) for n,p in chosen),
            }
        expected_reader = case not in ("detach_base", "detach_root")
        expected_cell = case not in ("freeze_cell", "detach_root")
        for block, expected in (("reader",expected_reader),("cells",expected_cell)):
            assert blocks[block]["finite"]
            if expected:
                assert blocks[block]["gradient_norm"] > 0, (case,block,blocks)
                assert blocks[block]["change_beyond_zero_gradient_decay_control"] > 1e-10, (case,block,blocks)
            else:
                assert blocks[block]["gradient_norm"] == 0, (case,block,blocks)
                assert blocks[block]["change_beyond_zero_gradient_decay_control"] == 0, (case,block,blocks)
        if expected_reader:
            assert all(row["gradient_norm"] > 0 and row["change_beyond_zero_gradient_decay_control"] > 1e-10
                       for row in reader_parameters.values()), (case,reader_parameters)
        if case != "product_contribution":
            assert blocks["head"]["gradient_norm"] > 0
            assert blocks["head"]["change_beyond_zero_gradient_decay_control"] > 0
        records[case] = {"loss_value":float(loss.detach()),"blocks":blocks,
                         "reader_parameters":reader_parameters,
                         "forward_value_difference_for_product_isolation":forward_discrepancy}
    return {"actual_loss_function":"MatryoshkaEncoder.loss", "optimizer":"AdamW(lr=0.0003, weight_decay=0.01)",
            "actual_parameter_projection_after_update":True,
            "weight_decay_excluded_as_learning_evidence":True,
            "cases":records}


def data_checks():
    from matryoshka_data import (FAMILIES, SPEC, generate, sample_metadata,
                                 stable_seed, heldout, training_inputs,
                                 _orthogonal_basis, _object_basis)
    records = {}
    sizes = {"train":SPEC["training_size"], "primitive_fit":4096,
             "assignment":2048,"compound_fit":4096}
    for family in FAMILIES:
        seen = set()
        counts_by_split = {}
        for split, size in sizes.items():
            seed = stable_seed(family, SPEC["split_seeds"][split], 0)
            factors, counts, _ = sample_metadata(size, seed)
            assert not bool(heldout(factors).any())
            assert set(np.unique(counts)) == {8,10}
            keys = {row.tobytes()+int(count).to_bytes(2,"little") for row,count in zip(factors,counts)}
            assert len(keys) == size
            assert not (seen & keys), (family,split,"configuration overlap")
            seen |= keys
            counts_by_split[split] = size
        batches = {}
        for split in ("train","new_combinations","contexts","larger_count"):
            batch = generate(family,split,64)
            assert np.isfinite(batch.x).all()
            assert batch.x.ndim == 2
            assert batch.x.shape[1] == (256 if family == "nonlinear_vector" else 3072)
            assert batch.x.min() >= 0 and batch.x.max() <= 1
            if split == "new_combinations":
                assert bool(heldout(batch.factors).all())
                # Every sign-flipped primitive quartet remains genuinely OOD.
                for coordinate in range(8):
                    changed = batch.factors.copy();changed[:,coordinate] *= -1
                    assert bool(heldout(changed).all())
            if split == "larger_count":
                assert bool((batch.counts == 12).all())
            batches[split] = {"shape":list(batch.x.shape),"min":float(batch.x.min()),"max":float(batch.x.max())}
        only_x = training_inputs(family,8)
        assert isinstance(only_x,np.ndarray) and only_x.ndim == 2
        basis = _object_basis() if family == "objects_image" else _orthogonal_basis(family)
        rank = int(np.linalg.matrix_rank(basis))
        assert rank == basis.shape[1], (family,rank,basis.shape)
        records[family] = {"disjoint_source_configurations":counts_by_split,
                           "render_samples":batches,"unshifted_template_rank":rank,
                           "training_api_returns_only_observations":True}
    return records


def actual_runner_checks(device):
    from matryoshka_train import train_step, optimizer_for, checkpoint, restore_rng, rng_state, diagnostics
    from matryoshka_data import generate
    model = make_model(3072,"nested",53,device)
    zero_control = copy.deepcopy(model)
    raw = generate("mixed_image","train",32,seed=419).x
    standardized = (raw-raw.mean(0))/np.maximum(raw.std(0),.05)
    x = torch.from_numpy(standardized[:6]).to(device)
    before = {n:p.detach().clone() for n,p in model.named_parameters()}
    loss,parts,projection = train_step(model,optimizer_for(model),x,"nested",True)
    control_optimizer = optimizer_for(zero_control)
    for (name,p),(control_name,control_p) in zip(model.named_parameters(),zero_control.named_parameters()):
        assert name == control_name
        control_p.grad = None if p.grad is None else torch.zeros_like(control_p)
    control_optimizer.step();zero_control.project_()
    control_parameters = dict(zero_control.named_parameters())
    rows = {}
    for name,parameter in model.named_parameters():
        if name.startswith("reader."):
            rows[name] = {"gradient_norm":norm([parameter.grad]),
                          "actual_update_norm":norm([parameter-before[name]]),
                          "update_beyond_decay_norm":norm([parameter-control_parameters[name]])}
            assert rows[name]["gradient_norm"] > 0 and rows[name]["update_beyond_decay_norm"] > 1e-10
    assert set(parts) == {8,16,32,64}
    assert_close(loss,torch.stack(list(parts.values())).mean())
    saved_gradients = {n:None if p.grad is None else p.grad.clone() for n,p in model.named_parameters()}
    saved_rng = rng_state(device)
    monitoring = diagnostics(model,x,2500,"nested")
    assert len(monitoring["port_gradient_norm_by_depth"]) == 4
    assert all(g > 0 for g in monitoring["port_gradient_norm_by_depth"])
    assert all((saved_gradients[n] is None and p.grad is None) or torch.equal(saved_gradients[n],p.grad)
               for n,p in model.named_parameters())
    assert all(torch.equal(value,rng_state(device)[key]) for key,value in saved_rng.items())

    # A tiny sacrificial full-width run checks the actual checkpoint format and
    # exact continuation into full_compute, including optimizer and both RNGs.
    source = make_model(96,"full",71,device)
    opt = optimizer_for(source)
    data = torch.randn(40,96,generator=torch.Generator().manual_seed(81)).to(device)
    stream = np.random.default_rng(171)
    torch.manual_seed(271)
    for _ in range(2):
        ids = torch.from_numpy(stream.integers(0,len(data),size=6)).to(device)
        train_step(source,opt,data[ids],"full")
    with tempfile.TemporaryDirectory(prefix="matryoshka-audit-") as temporary:
        path = Path(temporary)/"state.pt"
        checkpoint(path,source,opt,2,stream,device,{"training_seconds":0.0,"software_fixture_only":True})
        ids = torch.from_numpy(stream.integers(0,len(data),size=6)).to(device)
        uninterrupted_loss,_,_ = train_step(source,opt,data[ids],"full")
        uninterrupted_rng = rng_state(device)
        payload = torch.load(path,map_location="cpu",weights_only=False)
        resumed = make_model(96,"full_compute",71,device)
        resumed.load_state_dict(payload["model"])
        resumed_opt = optimizer_for(resumed)
        resumed_opt.load_state_dict(payload["optimizer"])
        for state in resumed_opt.state.values():
            for key,value in state.items():
                if isinstance(value,torch.Tensor):
                    state[key] = value.cpu() if key == "step" else value.to(device)
        resumed_stream = np.random.default_rng()
        resumed_stream.bit_generator.state = payload["data_rng"]
        restore_rng(payload["rng"],device)
        resumed_ids = torch.from_numpy(resumed_stream.integers(0,len(data),size=6)).to(device)
        assert torch.equal(ids,resumed_ids)
        resumed_loss,_,_ = train_step(resumed,resumed_opt,data[resumed_ids],"full")
        errors = [assert_close(p,q) for p,q in zip(source.parameters(),resumed.parameters())]
        assert_close(uninterrupted_loss,resumed_loss)
        resumed_rng = rng_state(device)
        assert all(torch.equal(uninterrupted_rng[key],resumed_rng[key]) for key in uninterrupted_rng)
    return {"actual_campaign_function":"matryoshka_train.train_step",
            "actual_campaign_optimizer":"matryoshka_train.optimizer_for",
            "actual_image_input_width":3072,"complete_rendered_observations_only":True,
            "reader_parameter_updates":rows,"projection_recorded":projection is not None,
            "periodic_monitoring":monitoring,"monitoring_preserves_gradients_and_rng":True,
            "checkpoint_continuation_max_parameter_error":max(errors),
            "checkpoint_data_and_noise_rng_exact":True,"full_compute_continues_full_objective":True}


def fixture_suite():
    sources=sorted(HERE.glob("test_matryoshka*.py"))
    result=subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider",
                           *map(str,sources)],cwd=HERE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    assert result.returncode==0, result.stdout
    matched=re.search(r"(\d+) passed",result.stdout)
    assert matched, result.stdout
    return {"tests":int(matched.group(1)),"failures":0,"errors":0,"pytest_output":result.stdout,
            "source_hashes":{p.name:sha(p) for p in sources}}


def verify_oracle_evidence():
    path=HERE/"matryoshka_oracle_audit.json"
    record=json.loads(path.read_text())
    assert record["software_oracle_fixture_only"] and not record["scientific_model_trained"]
    assert record["coverage_complete"] and record["composition_pass"] and not record["failed_metrics"]
    for name,expected in record["source_hashes"].items():
        assert sha(HERE/name)==expected, (name,"oracle fixture must be repeated after a source change")
    return {"path":str(path),"sha256":sha(path),"all_full_coverage_gates_passed":True,
            "scientific_model_trained":False,"source_hashes":record["source_hashes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu","mps"))
    parser.add_argument("--output", type=Path, default=HERE/"matryoshka_core_audit.json")
    parser.add_argument("--accept-reviewed-implementation", action="store_true")
    parser.add_argument("--manifest-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert sha(HERE/"MATRYOSHKA_COMPOSITION_PROPOSAL.md") == APPROVED
    result = {"accepted":False, "reviewer":"/root/matryoshka_implementation_auditor",
              "proposal_sha256":APPROVED, "device":args.device,"torch":torch.__version__,
              "software_fixtures_only":True,"scientific_experiments_run":False,
              "projection_checks":projection_checks(args.device),
              "architecture_checks":architecture_checks(args.device),
              "actual_encoder_update_evidence":gradient_update_evidence(args.device),
              "independent_data_checks":data_checks(),
              "actual_runner_checks":actual_runner_checks(args.device),
              "software_fixture_suite":fixture_suite(),
              "manual_data_evaluator_runner_review_complete":MANUAL_REVIEW_COMPLETE,
              "source_sha256":{p.name:sha(p) for p in sorted(HERE.glob("matryoshka_*.py"))},
              "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
    if args.accept_reviewed_implementation:
        assert MANUAL_REVIEW_COMPLETE, "Core checks alone do not authorize the scientific campaign"
        assert args.manifest_dir is not None, "Acceptance must bind the frozen execution manifest"
        from matryoshka_train import verify_manifest
        manifest=verify_manifest(args.manifest_dir,require_audit=False)
        assert manifest["proposal_sha256"]==APPROVED
        assert manifest["device"]==args.device
        assert manifest["seeds"]==[0,1,2,3,4]
        assert manifest["training"]["steps"]==50000 and manifest["training"]["batch_size"]==32
        result["oracle_evaluator_evidence"]=verify_oracle_evidence()
        result["accepted"] = True
        result["status"] = "accepted"
        result["manifest_sha256"] = sha(args.manifest_dir/"manifest.json")
        result["code_hashes"] = manifest["code_hashes"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"accepted":result["accepted"],"device":args.device,"output":str(args.output),
                      "core_checks":"passed", "experiment":"not run"}))


if __name__ == "__main__":
    main()
