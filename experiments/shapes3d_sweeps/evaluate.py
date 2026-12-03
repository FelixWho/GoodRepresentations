"""Frozen projector responses to single-factor Shapes3D sweeps."""
import numpy as np
import torch

from common.datasets.shapes3d import FACTORS, dataset_manifest, open_images
from common.datasets.shapes3d.sweeps import (
    PANEL_SEED, SWEEPS_PER_FACTOR, factor_shares, independent_assignment, make_panels, response_matrix,
)
from hypercube.shared.report import plt, save, table
from hypercube.coupled.core import write_json
from hypercube.coupled.shapes import evaluation_plan
from . import ring


def write_matrix(path, matrix):
    table(path, [dict(block=i + 1, **dict(zip(FACTORS, row))) for i, row in enumerate(matrix)])


@torch.inference_mode()
def evaluate(model, data, device, width, panels, ids, out, *, ring_pairs=False):
    model.eval()
    if ring_pairs:
        plan = evaluation_plan("A", shared_sweeps=True)
        ids = np.union1d(ids, plan["probe_fit"] + plan["probe_test"])
    pixels = open_images(data)
    bank = []
    for start in range(0, len(ids), 128):
        x = torch.from_numpy(pixels[ids[start:start + 128]]).permute(0, 3, 1, 2)
        bank.append(model(x.to(device).float() / 255).cpu().numpy())
    bank = np.concatenate(bank)

    def encode(indices):
        return bank[np.searchsorted(ids, indices)]

    groups = None
    if ring_pairs:
        bank = bank.astype(np.float64)
        write_json(out / "probe_split.json", {key: plan[key] for key in ("probe_fit", "probe_test")})
        write_ring_probes(encode, plan, dataset_manifest(data)["levels"], out)
        groups = ring.PAIRS
    calibration = response_matrix(encode, panels["calibration"], width, groups=groups)
    test = response_matrix(encode, panels["test"], width, groups=groups)
    write_sweep_tables(calibration, test, out)

    plot_response(test, out)


def write_ring_probes(encode, plan, levels, out):
    from hypercube.coupled.geometry import probe_metrics

    groups = [(f"pair_{a + 1}_{b + 1}", [a, b]) for a, b in ring.PAIRS]
    rows = []
    for name, columns in [*groups, ("all_6", range(ring.DIM))]:
        scores = probe_metrics(encode, plan, None, levels, linear_columns=columns)
        rows.append(dict(representation=name, **scores))
    table(out / "factor_probes.csv", rows)


def write_sweep_tables(calibration, test, out):
    write_matrix(out / "calibration_response.csv", calibration)
    write_matrix(out / "test_response.csv", test)

    shares = factor_shares(test)
    write_matrix(out / "test_factor_share.csv", shares)
    order = independent_assignment(calibration)
    rows = []
    for f, (name, j) in enumerate(zip(FACTORS, order)):
        row = dict(factor=name, block=None, test_movement=None, test_factor_share=None)
        if j >= 0:
            row.update(block=j + 1, test_movement=test[j, f], test_factor_share=shares[j, f])
        rows.append(row)
    table(out / "selected_blocks.csv", rows)
    (out / "selected_blocks_one_to_one.csv").unlink(missing_ok=True)
    return order


def plot_response(test, out):
    fig, ax = plt.subplots(figsize=(8, min(17, max(4, 0.35 * len(test)))))
    image = ax.imshow(test, aspect="auto", interpolation="nearest", vmin=0, cmap="viridis")
    ax.set_xticks(range(len(FACTORS)), [f.replace("_", "\n") for f in FACTORS])
    ticks = np.arange(0, len(test), max(1, int(np.ceil(len(test) / 32))))
    ax.set_yticks(ticks, ticks + 1)
    ax.set(xlabel="Swept factor", ylabel="Block (1-based)", title="Test-sweep projector responses")
    fig.colorbar(image, ax=ax, label="Mean squared displacement")
    save(fig, out / "test_response.png")
