import numpy as np
import torch
import diagnose_matryoshka as diagnostic
from matryoshka_core import make_model


def small_spec(monkeypatch):
    monkeypatch.setitem(diagnostic.SPEC,"noise_repeats",1)
    monkeypatch.setitem(diagnostic.SPEC,"bootstrap_repeats",40)
    torch.set_num_threads(2)


def test_literal_copies_are_functionally_interchangeable(monkeypatch):
    small_spec(monkeypatch)
    model = make_model(64)
    x = torch.randn(32,64)
    clean = torch.tanh(x)[:,None].repeat(1,16,1)
    # The path-identity assertion needs the supplied clean codes to equal the
    # reader. Supply this known fixture through a test-only reader.
    class CopyReader(torch.nn.Module):
        def forward(self,x):
            return torch.tanh(x)[:,None].repeat(1,16,1).reshape(len(x),-1)
    model.reader = CopyReader()
    result, error = diagnostic.substitutions(model,x,clean)
    assert error == 0
    for name in ("mean_broadcast","port_permutation",*[f"copy_port_{i}" for i in range(16)]):
        assert abs(result[name]["paired_nested_loss_change"]) < 1e-7
    similarity = diagnostic.code_similarity(clean.numpy())["64"]
    assert similarity["centered_coordinate_cosine"]["min"] > .999999
    assert similarity["centered_port_disagreement_relative_variance"] < 1e-20


def test_distinct_operand_control_rejects_broadcast(monkeypatch):
    small_spec(monkeypatch)
    model = make_model(64,"one_child")
    with torch.no_grad():
        cell = model.cells[0]
        cell.linear.zero_(); cell.linear[0,cell.row==cell.col] = 1
        cell.bias.zero_(); cell.mix.zero_(); cell.products.zero_()
        model.head.weight.copy_(torch.eye(64)); model.head.bias.zero_()
    class DistinctReader(torch.nn.Module):
        def forward(self,x):
            return torch.stack([torch.roll(torch.tanh(x),i*3,1) for i in range(16)],1).reshape(len(x),-1)
    model.reader = DistinctReader()
    x = torch.randn(64,64)
    clean = model.reader(x).reshape(-1,16,64)
    result, error = diagnostic.substitutions(model,x,clean)
    assert error < 1e-7
    assert result["mean_broadcast"]["paired_nested_loss_change"] > .1
    assert result["port_permutation"]["paired_nested_loss_change"] > .1


def test_additive_witness_is_same_class_and_loss_without_source_mutation():
    torch.set_num_threads(2)
    model = make_model(32,"additive")
    before = {k:v.clone() for k,v in model.state_dict().items()}
    witness, proof = diagnostic.additive_witness(model,torch.randn(128,32))
    assert proof["maximum_loss_difference"] == 0
    assert witness.config.condition == "nested" and witness.cells[0].rank == 8
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())
    assert witness.norm_report()["cells"][0]["combined_row_l1_max"] <= 1+1e-6
