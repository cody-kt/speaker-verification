"""Run with: python -m unittest discover tests"""

import math
import unittest

import torch
import torch.nn.functional as F

from sv.loss.aam_softmax import AAMSoftmax


class AAMSoftmaxTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.embeddings = torch.randn(8, 16)
        self.labels = torch.randint(5, (8,))

    def make_loss(self, weight, **kwargs):
        weight = torch.tensor(weight)
        loss_fn = AAMSoftmax(weight.shape[1], weight.shape[0], **kwargs)
        loss_fn.weight.data.copy_(weight)
        return loss_fn

    def test_zero_margin_is_scaled_cosine_softmax(self):
        loss_fn = AAMSoftmax(16, 5, margin=0.0)
        loss, cos = loss_fn(self.embeddings, self.labels)
        expected_cos = F.cosine_similarity(
            self.embeddings.unsqueeze(1), loss_fn.weight.unsqueeze(0), dim=-1).detach()
        torch.testing.assert_close(cos, expected_cos)
        torch.testing.assert_close(loss, F.cross_entropy(30 * expected_cos, self.labels))

    def test_hand_computed(self):
        # 40 degrees from the true speaker, 50 from the other
        theta = math.radians(40)
        loss_fn = self.make_loss([[1.0, 0.0], [0.0, 1.0]], margin=0.2, scale=10.0)
        embedding = torch.tensor([[math.cos(theta), math.sin(theta)]])
        loss, cos = loss_fn(embedding, torch.tensor([0]))
        gap = 10 * (math.sin(theta) - math.cos(theta + 0.2))
        self.assertAlmostEqual(loss.item(), math.log(1 + math.exp(gap)), places=5)
        # The returned cosines have no margin
        self.assertAlmostEqual(cos[0, 0].item(), math.cos(theta), places=5)

    def test_loss_always_rises_with_angle(self):
        # The other speaker stays at 90 degrees, so only the true angle changes
        loss_fn = self.make_loss([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], scale=1.0)
        losses = torch.stack([
            loss_fn(torch.tensor([[math.cos(t), math.sin(t), 0.0]]), torch.tensor([0]))[0]
            for t in torch.linspace(0, math.pi, 100).tolist()
        ])
        self.assertTrue((losses.diff() > 0).all())

    def test_gradients_are_finite_at_extreme_angles(self):
        for sign in (1.0, -1.0):
            with self.subTest(sign=sign):
                loss_fn = self.make_loss([[1.0, 0.0], [0.0, 1.0]])
                embedding = torch.tensor([[sign, 0.0]], requires_grad=True)
                loss_fn(embedding, torch.tensor([0]))[0].backward()
                self.assertTrue(embedding.grad.isfinite().all())
                self.assertTrue(loss_fn.weight.grad.isfinite().all())

    def test_embedding_length_does_not_matter(self):
        loss_fn = AAMSoftmax(16, 5)
        torch.testing.assert_close(loss_fn(self.embeddings, self.labels)[0],
                                   loss_fn(7 * self.embeddings, self.labels)[0])

    def test_autocast_does_not_change_the_loss(self):
        loss_fn = AAMSoftmax(16, 5)
        expected, _ = loss_fn(self.embeddings, self.labels)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual, _ = loss_fn(self.embeddings, self.labels)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
