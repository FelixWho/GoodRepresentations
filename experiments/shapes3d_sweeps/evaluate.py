"""Frozen projector responses to single-factor Shapes3D sweeps."""
import numpy as np
import torch

from common.datasets.shapes3d import FACTORS, sweep_panels
from hypercube.shared.report import plt, save, table


PANEL_SEED = 706
SWEEPS_PER_FACTOR = 32


def make_panels():
    """The same evaluation scenes for every method and training seed."""
    rng = np.random.default_rng(PANEL_SEED)
    reserved = set()
    panels = {split: sweep_panels(rng, "A", reserved, count=SWEEPS_PER_FACTOR)
              for split in ("calibration", "test")}
    return panels, np.array(sorted(reserved))


def response_matrix(encode, panels, width):
    """Rows are blocks, columns are factors. Each sweep has equal weight."""
    columns = []
    for sweeps in panels:
        movement = []
        for ids in sweeps:
            z = encode(ids).astype(np.float64, copy=False)
            blocks = z.reshape(len(ids), -1, width)
            a, b = np.triu_indices(len(ids), k=1)
            movement.append(np.square(blocks[a] - blocks[b]).sum(axis=-1).mean(axis=0))
        columns.append(np.mean(movement, axis=0))
    matrix = np.column_stack(columns)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite projector response")
    return matrix


def write_matrix(path, matrix):
    table(path, [dict(block=i + 1, **dict(zip(FACTORS, row))) for i, row in enumerate(matrix)])


@torch.inference_mode()
def evaluate(model, data, device, width, panels, ids, out):
    model.eval()
    pixels = np.load(data / "images.npy", mmap_mode="r")
    bank = []
    for start in range(0, len(ids), 128):
        x = torch.from_numpy(pixels[ids[start:start + 128]]).permute(0, 3, 1, 2)
        bank.append(model(x.to(device).float() / 255).cpu().numpy())
    bank = np.concatenate(bank)

    def encode(indices):
        return bank[np.searchsorted(ids, indices)]

    calibration = response_matrix(encode, panels["calibration"], width)
    test = response_matrix(encode, panels["test"], width)
    write_matrix(out / "calibration_response.csv", calibration)
    write_matrix(out / "test_response.csv", test)

    totals = test.sum(axis=0)
    shares = np.divide(test, totals, out=np.full_like(test, np.nan), where=totals > 0)
    write_matrix(out / "test_factor_share.csv", shares)
    matches = []
    for f, name in enumerate(FACTORS):
        column = calibration[:, f]
        winners = np.flatnonzero(column == column.max())
        row = dict(factor=name, block=None, test_movement=None, test_factor_share=None)
        if column.max() > 0 and len(winners) == 1:
            j = winners[0]
            row.update(block=j + 1, test_movement=test[j, f], test_factor_share=shares[j, f])
        matches.append(row)
    table(out / "selected_blocks.csv", matches)

    fig, ax = plt.subplots(figsize=(8, min(17, max(4, 0.35 * len(test)))))
    image = ax.imshow(test, aspect="auto", interpolation="nearest", vmin=0, cmap="viridis")
    ax.set_xticks(range(len(FACTORS)), [f.replace("_", "\n") for f in FACTORS])
    ticks = np.arange(0, len(test), max(1, int(np.ceil(len(test) / 32))))
    ax.set_yticks(ticks, ticks + 1)
    ax.set(xlabel="Swept factor", ylabel="Block (1-based)", title="Held-out projector responses")
    fig.colorbar(image, ax=ax, label="Mean squared displacement")
    save(fig, out / "test_response.png")
