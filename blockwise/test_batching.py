import unittest
from unittest.mock import patch

import torch

from common.sigreg import sigreg


def compare(device, dtype, views, batch, width, block, slices):
    rng = torch.Generator(device=device).manual_seed(17)
    z = torch.randn(views, batch, width, device=device, dtype=dtype, generator=rng)
    z = (0.6 * z + 0.2).requires_grad_()
    state = rng.get_state()
    directions = torch.randn(width // block, block, slices, device=device, dtype=dtype, generator=rng)
    rng.set_state(state)
    actual = sigreg(z, slices, block_size=block, generator=rng)
    with patch("common.sigreg.torch.randn", side_effect=directions.unbind()):
        reference = torch.stack([sigreg(chunk, slices) for chunk in z.split(block, -1)]).mean()
    actual_grad, = torch.autograd.grad(actual, z)
    reference_grad, = torch.autograd.grad(reference, z)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(actual_grad, reference_grad)
    return (actual - reference).abs().item(), (actual_grad - reference_grad).abs().max().item()


class BatchingTests(unittest.TestCase):
    def test_distinct_block_directions_and_views(self):
        compare("cpu", torch.float64, 3, 13, 20, 4, 7)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_experiment_shape(self):
        loss, grad = compare("cuda", torch.float32, 2, 256, 128, 8, 16)
        print(f"CUDA absolute loss difference={loss:.3g}, max gradient difference={grad:.3g}")
