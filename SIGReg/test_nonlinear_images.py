"""Renderer and encoder checks for the controlled-image experiment."""

import unittest
import numpy as np
import torch
from nonlinear_images import BlobImages, ImageConfig, ImageEncoder


class ImageTests(unittest.TestCase):
    def test_pixels_recover_all_input_coordinates(self):
        data = BlobImages(ImageConfig())
        x = torch.randn(256, 32, generator=torch.Generator().manual_seed(19)).clamp(-5,5)
        image = data.render(x).double()
        patch = image.reshape(-1,4,8,4,8).permute(0,1,3,2,4).reshape(-1,16,8,8)
        cx = 3.5 + .85**2 * (patch[:,:,3,4].log()-patch[:,:,3,3].log())
        cy = 3.5 + .85**2 * (patch[:,:,4,3].log()-patch[:,:,3,3].log())
        recovered = 2*torch.atanh((torch.stack([cx,cy],-1)-3.5)/2)
        np.testing.assert_allclose(recovered.reshape(-1,32).numpy(), x[:,data.order].numpy(), atol=2e-5)

    def test_reliability_swap_moves_groups_only(self):
        a = BlobImages(ImageConfig())
        b = BlobImages(ImageConfig(swap_layout=True))
        self.assertTrue(torch.equal(b.order, (a.order+16)%32))
        self.assertTrue(torch.equal(a.rho,b.rho))

    def test_shared_factor_noise_model(self):
        data = BlobImages(ImageConfig())
        # Avoid rendering a large image batch when testing the pair generator.
        data.render = lambda x: x
        _,x,s = data.sample(50000,torch.Generator().manual_seed(17))
        np.testing.assert_allclose((x[0]*x[1]).mean(0),data.rho,atol=.025)
        np.testing.assert_allclose((x[0]*s).mean(0),data.rho.sqrt(),atol=.025)

    def test_nonlinear_layers_receive_gradients(self):
        torch.manual_seed(1)
        model=ImageEncoder()
        data=BlobImages(ImageConfig())
        images,_,_=data.sample(8,torch.Generator().manual_seed(18))
        z=model(images[0])
        self.assertEqual(tuple(z.shape),(8,32))
        z.square().mean().backward()
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()))


if __name__=='__main__':
    unittest.main()
