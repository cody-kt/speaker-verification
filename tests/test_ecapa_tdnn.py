"""Run with: python -m unittest discover tests"""

import unittest

import torch
from torch import nn

from sv.model.ecapa_tdnn import (AttentiveStatsPooling, ConvBlock, EcapaTdnn, Res2Conv,
                                 SERes2Block, SqueezeExcitation)


class LayerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(4, 16, 50)

    def test_conv_block_keeps_the_number_of_frames(self):
        for kernel_size, dilation in ((1, 1), (5, 1), (3, 2), (3, 3), (3, 4)):
            with self.subTest(kernel_size=kernel_size, dilation=dilation):
                block = ConvBlock(16, 24, kernel_size, dilation)
                self.assertEqual(block(self.x).shape, (4, 24, 50))

    def test_res2conv_feeds_each_group_to_the_next(self):
        layer = Res2Conv(16, kernel_size=3, dilation=2, groups=4).eval()
        x1, x2, x3, x4 = self.x.chunk(4, dim=1)
        y2 = layer.convs[0](x2)
        y3 = layer.convs[1](x3 + y2)
        y4 = layer.convs[2](x4 + y3)
        expected = torch.cat([x1, y2, y3, y4], dim=1)
        torch.testing.assert_close(layer(self.x), expected)

    def test_res2conv_rejects_uneven_groups(self):
        with self.assertRaisesRegex(ValueError, "do not split"):
            Res2Conv(18, kernel_size=3, dilation=2, groups=4)

    def test_squeeze_excitation_applies_one_gain_per_channel(self):
        layer = SqueezeExcitation(16, bottleneck=4)
        gain = layer.gain(self.x.mean(dim=2))
        expected = torch.einsum("bct,bc->bct", self.x, gain)
        torch.testing.assert_close(layer(self.x), expected)

    def test_block_has_a_residual_connection(self):
        block = SERes2Block(16, kernel_size=3, dilation=2).eval()
        # Gains of about 0 silence the layers, leaving only the input
        nn.init.zeros_(block.layers[3].gain[2].weight)
        nn.init.constant_(block.layers[3].gain[2].bias, -100)
        torch.testing.assert_close(block(self.x), self.x)


class AttentiveStatsPoolingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_equal_weights_give_plain_mean_and_std(self):
        pool = AttentiveStatsPooling(16)
        nn.init.zeros_(pool.attention[2].weight)
        nn.init.zeros_(pool.attention[2].bias)
        x = torch.randn(4, 16, 50)
        expected = torch.cat([x.mean(dim=2), x.std(dim=2, correction=0)], dim=1)
        torch.testing.assert_close(pool(x), expected)

    def test_hand_computed_weights(self):
        pool = AttentiveStatsPooling(1)
        weights = torch.tensor([[[0.5, 0.5, 0.0]]])
        pool.attention.register_forward_hook(lambda *_: weights)
        # The last frame has no weight, so only 1 and 3 count
        actual = pool(torch.tensor([[[1.0, 3.0, 100.0]]]))
        torch.testing.assert_close(actual, torch.tensor([[2.0, 1.0]]))

    def test_attention_sees_the_clip_mean_and_std(self):
        pool = AttentiveStatsPooling(1)
        seen = []
        pool.attention.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        pool(torch.tensor([[[1.0, 3.0]]]))
        expected = torch.tensor([[[1.0, 3.0], [2.0, 2.0], [1.0, 1.0]]])
        torch.testing.assert_close(seen[0], expected)

    def test_constant_input_has_finite_gradients(self):
        x = torch.zeros(2, 16, 50, requires_grad=True)
        AttentiveStatsPooling(16)(x).sum().backward()
        self.assertTrue(x.grad.isfinite().all())


class EcapaTdnnTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.small = EcapaTdnn(channels=16, pooled_channels=24, embed_dim=8)

    def test_any_clip_length_gives_one_embedding(self):
        for frames in (200, 301, 1000):
            with self.subTest(frames=frames):
                self.assertEqual(self.small(torch.randn(2, 80, frames)).shape, (2, 8))

    def test_default_parameter_count(self):
        # The paper reports 6.2M for 512 channels
        count = sum(p.numel() for p in EcapaTdnn().parameters())
        self.assertEqual(count, 6_191_104)

    def test_blocks_are_chained_and_all_aggregated(self):
        inputs, outputs, aggregated = [], [], []

        def record(_, args, output):
            inputs.append(args[0])
            outputs.append(output)

        for block in self.small.blocks:
            block.register_forward_hook(record)
        self.small.aggregate.register_forward_pre_hook(
            lambda _, args: aggregated.append(args[0]))
        self.small(torch.randn(2, 80, 100))
        torch.testing.assert_close(inputs[1:], outputs[:-1])
        torch.testing.assert_close(aggregated[0], torch.cat(outputs, dim=1))

    def test_every_parameter_gets_a_finite_gradient(self):
        embeddings = self.small(torch.randn(4, 80, 100))
        # Random weights, because BatchNorm makes a plain sum constant
        (embeddings * torch.randn_like(embeddings)).sum().backward()
        for name, p in self.small.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(p.grad)
                self.assertTrue(p.grad.isfinite().all())

    def test_eval_embedding_does_not_depend_on_the_batch(self):
        self.small.eval()
        x = torch.randn(4, 80, 100)
        torch.testing.assert_close(self.small(x[:1]), self.small(x)[:1],
                                   rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
