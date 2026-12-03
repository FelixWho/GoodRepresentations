"""Single-factor panels and mean squared movement shared by Shapes3D experiments."""
import numpy as np

from . import sweep_panels


PANEL_SEED = 706
SWEEPS_PER_FACTOR = 32


def make_panels():
    """The same evaluation scenes for every method and training seed."""
    rng = np.random.default_rng(PANEL_SEED)
    reserved = set()
    panels = {split: sweep_panels(rng, "A", reserved, count=SWEEPS_PER_FACTOR)
              for split in ("calibration", "test")}
    return panels, np.array(sorted(reserved))


def response_matrix(encode, panels, width, *, groups=None):
    """Rows are blocks, columns are factors. Each sweep has equal weight."""
    columns = []
    for sweeps in panels:
        movement = []
        for ids in sweeps:
            z = encode(ids).astype(np.float64, copy=False)
            blocks = z.reshape(len(ids), -1, width) if groups is None else z[:, groups]
            a, b = np.triu_indices(len(ids), k=1)
            movement.append(np.square(blocks[a] - blocks[b]).sum(axis=-1).mean(axis=0))
        columns.append(np.mean(movement, axis=0))
    matrix = np.column_stack(columns)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite projector response")
    return matrix


def factor_shares(matrix):
    totals = matrix.sum(axis=0)
    return np.divide(matrix, totals, out=np.full(matrix.shape, np.nan), where=totals > 0)


def independent_assignment(calibration):
    """Pick each factor's unique positive calibration maximum, or -1 if undefined."""
    best = calibration.max(axis=0)
    tied = (calibration == best).sum(axis=0) != 1
    return np.where((best > 0) & ~tied, calibration.argmax(axis=0), -1)
