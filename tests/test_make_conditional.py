import unittest

import torch

from scripts.make_conditional import convert_D, repair_D, widen
from training.networks_stylegan2 import Discriminator


class ConditioningTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.base = Discriminator(c_dim=0, img_resolution=8, img_channels=3, channel_base=256,
                                  channel_max=32, epilogue_kwargs=dict(mbstd_group_size=5))
        self.images = torch.randn(5, 3, 8, 8)
        self.labels = torch.eye(5)

    def test_convert_preserves_logits_and_allows_independent_updates(self):
        d = convert_D(self.base, 5)
        before = self.base(self.images, None)
        torch.testing.assert_close(d(self.images, self.labels), before)
        d.b4.out.requires_grad_(True)
        opt = torch.optim.Adam(d.b4.out.parameters(), lr=0.00025, betas=(0.0, 0.99))
        real = d(self.images, self.labels)
        fake = d(torch.randn_like(self.images), self.labels)
        (torch.nn.functional.softplus(-real) + torch.nn.functional.softplus(fake)).mean().backward()
        self.assertEqual(int(torch.linalg.matrix_rank(d.b4.out.weight.grad)), 5)
        opt.step()
        projection = d.mapping(None, self.labels).double() @ d.b4.out.weight.double()
        self.assertGreater(int(torch.linalg.matrix_rank(projection)), 1)

    def test_repair_preserves_existing_class_scores(self):
        d = convert_D(self.base, 5)
        last = d.mapping.fc7
        last.weight.copy_(last.weight[:1].clone().expand_as(last.weight) * 0.1)
        before = d(self.images, self.labels)
        repair_D(d)
        torch.testing.assert_close(d(self.images, self.labels), before)
        with self.assertRaisesRegex(ValueError, 'already asymmetric'):
            repair_D(d)

    def test_widen_legacy_projection(self):
        d = convert_D(self.base, 4)
        d.mapping.fc7.weight.zero_()
        wider = widen(d, 5)
        torch.testing.assert_close(wider(self.images, self.labels), self.base(self.images, None))
        self.assertEqual(int(torch.linalg.matrix_rank(wider.mapping(None, self.labels))), 5)
