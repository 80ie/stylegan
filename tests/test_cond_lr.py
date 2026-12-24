import copy
import unittest

import torch

from training.networks_stylegan2 import Generator
from training.training_loop import step_with_cond_lr


class CondLrStepTest(unittest.TestCase):
    def test_scales_only_fc0_cond_columns(self):
        torch.manual_seed(0)
        g1 = Generator(z_dim=16, c_dim=5, w_dim=16, img_resolution=8, img_channels=3,
                       mapping_kwargs=dict(num_layers=2), channel_base=64, channel_max=16)
        g2 = copy.deepcopy(g1)
        opt1 = torch.optim.Adam(g1.parameters(), lr=1e-3, betas=(0.0, 0.99))
        opt2 = torch.optim.Adam(g2.parameters(), lr=1e-3, betas=(0.0, 0.99))

        prev_wc2 = g2.mapping.fc0.weight[:, g2.z_dim:].detach().clone()
        for _ in range(3):
            w0_before = g1.mapping.fc0.weight.detach().clone()
            for p1, p2 in zip(g1.parameters(), g2.parameters()):
                grad = torch.randn_like(p1) * 1e-3
                p1.grad = grad.clone()
                p2.grad = grad.clone()
            opt1.step()
            step_with_cond_lr(opt2, g2, 3.0)

            for (name, p1), (_, p2) in zip(g1.named_parameters(), g2.named_parameters()):
                if name == 'mapping.fc0.weight':
                    torch.testing.assert_close(p1[:, :g1.z_dim], p2[:, :g2.z_dim], atol=0, rtol=0)
                    d1 = p1[:, g1.z_dim:] - w0_before[:, g1.z_dim:]
                    d2 = p2[:, g2.z_dim:] - prev_wc2
                    torch.testing.assert_close(d2, 3.0 * d1, atol=1e-6, rtol=1e-5)
                else:
                    torch.testing.assert_close(p1, p2, atol=0, rtol=0)
            prev_wc2 = g2.mapping.fc0.weight[:, g2.z_dim:].detach().clone()

        for p1, p2 in zip(g1.parameters(), g2.parameters()):
            torch.testing.assert_close(opt1.state[p1]['exp_avg_sq'], opt2.state[p2]['exp_avg_sq'], atol=0, rtol=0)
