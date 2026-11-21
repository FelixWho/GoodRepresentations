"""Campaign integrity tests independent of semantic experiment outcomes."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from matryoshka_core import make_model
from matryoshka_train import (checkpoint, optimizer_for, restore_rng, seed_noise,
                             train_step, atomic_json, sha256, verify_manifest, HERE)


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    torch.set_num_threads(1)
    x=torch.linspace(-1,1,64*24).reshape(64,24)
    model=make_model(24,seed=13)
    opt=optimizer_for(model)
    rng=np.random.default_rng(124);seed_noise(13)
    idx=rng.integers(0,len(x),32)
    train_step(model,opt,x[idx],"full")
    checkpoint(tmp_path/"saved.pt",model,opt,1,rng,"cpu",{"training_seconds":1.,"manifest_sha256":"fixture"})
    expected_idx=rng.integers(0,len(x),32)
    train_step(model,opt,x[expected_idx],"full")
    expected={k:v.clone() for k,v in model.state_dict().items()}
    saved=torch.load(tmp_path/"saved.pt",weights_only=False,map_location="cpu")
    resumed=make_model(24,seed=999)
    resumed.load_state_dict(saved["model"])
    resumed_opt=optimizer_for(resumed);resumed_opt.load_state_dict(saved["optimizer"])
    resumed_rng=np.random.default_rng();resumed_rng.bit_generator.state=saved["data_rng"]
    restore_rng(saved["rng"],"cpu")
    actual_idx=resumed_rng.integers(0,len(x),32)
    np.testing.assert_array_equal(actual_idx,expected_idx)
    train_step(resumed,resumed_opt,x[actual_idx],"full")
    for key,value in resumed.state_dict().items():
        torch.testing.assert_close(value,expected[key],atol=0,rtol=0)


def test_campaign_requires_exact_independent_admission(tmp_path):
    manifest={"code_hashes":{"matryoshka_core.py":sha256(HERE/"matryoshka_core.py")},
              "torch":torch.__version__,"numpy":np.__version__}
    atomic_json(tmp_path/"manifest.json",manifest)
    digest=sha256(tmp_path/"manifest.json")
    (tmp_path/"manifest.sha256").write_text(digest+"\n")
    with pytest.raises(FileNotFoundError):verify_manifest(tmp_path,require_audit=True)
    atomic_json(tmp_path/"audit_acceptance.json",{"status":"accepted","manifest_sha256":"wrong",
                                               "code_hashes":manifest["code_hashes"]})
    with pytest.raises(RuntimeError):verify_manifest(tmp_path,require_audit=True)
    atomic_json(tmp_path/"audit_acceptance.json",{"status":"accepted","manifest_sha256":digest,
                                               "code_hashes":manifest["code_hashes"]})
    assert verify_manifest(tmp_path,require_audit=True)==manifest
    manifest["unauthorized_change"]=True
    atomic_json(tmp_path/"manifest.json",manifest)
    with pytest.raises(RuntimeError,match="modified"):verify_manifest(tmp_path,require_audit=True)
