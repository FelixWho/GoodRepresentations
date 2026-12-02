"""Fixed Shapes3D evaluation plan for the coupled experiments."""
import numpy as np
from common.datasets.shapes3d.sweeps import make_panels

from common.datasets.shapes3d import (
    FACTORS, HOLDOUT, OU_RHO, PAIRS, SIZES, TRAINING_PAIR, dataset_manifest, factors,
    gaussian_ids, gaussian_pair_ids, index, prepare, seen, sweep_panels,
)


def evaluation_plan(protocol, *, shared_sweeps=False):
    rng = np.random.default_rng(706)
    if shared_sweeps:
        if protocol != "A":
            raise ValueError("Full-grid factor sweeps require protocol A")
        panels, ids = make_panels()
        calibration, test = panels["calibration"], panels["test"]
        reserved = set(ids)
    else:
        reserved = set()
        calibration = sweep_panels(rng, protocol, reserved)
    # Every gallery includes all 40 hue/shape targets at one nuisance configuration.
    galleries = []
    while len(galleries) < 12:
        states = np.tile(rng.integers(SIZES), (40, 1))
        states[:, [2, 4]] = PAIRS
        ids = index(states)
        if reserved.isdisjoint(ids):
            galleries.append(ids.tolist())
            reserved.update(ids)
    if not shared_sweeps:
        test = sweep_panels(rng, protocol, reserved)
    all_ids = np.arange(np.prod(SIZES))
    eligible = all_ids[seen(factors(all_ids), protocol) & ~np.isin(all_ids, list(reserved))]
    fit, query = rng.choice(eligible, size=(2, 2048), replace=False)
    return dict(
        protocol=protocol,
        holdout=HOLDOUT if protocol == "B" else (),
        calibration_sweeps=calibration,
        test_sweeps=test,
        galleries=galleries,
        probe_fit=fit.tolist(),
        probe_test=query.tolist(),
    )


if __name__ == "__main__":
    from common.datasets.shapes3d.__main__ import main

    main()
