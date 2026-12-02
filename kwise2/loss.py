"""Overlapping pairwise Gaussian marginals."""
from common.coordinate_groups import choose_groups
from common.sigreg import sigreg


def regularizer(z, pairs, projections_per_pair, subset_rng, projection_rng):
    groups = choose_groups(z.size(-1), 2, pairs, subset_rng)
    # Each consecutive two-column block is one selected pair of original coordinates.
    paired = z.float()[..., groups].flatten(-2)
    return sigreg(paired, projections_per_pair, block_size=2, generator=projection_rng)
