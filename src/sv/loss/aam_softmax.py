"""Additive angular margin softmax (ArcFace) loss."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class AAMSoftmax(nn.Module):
    """Classify training speakers by angle, with a margin on the true speaker.

    The weights are trainable, so give this module's parameters to the optimizer.
    """

    def __init__(self, embed_dim: int, n_speakers: int,
                 margin: float = 0.2, scale: float = 30.0) -> None:
        super().__init__()
        self.margin = margin  # radians
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(n_speakers, embed_dim))
        nn.init.xavier_normal_(self.weight)

    def forward(self, embeddings: torch.Tensor,
                labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mean loss and the (batch, n_speakers) cosines without margin."""
        # Small angles need full precision
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            cos = F.linear(F.normalize(embeddings.float()),
                           F.normalize(self.weight.float()))
            target = cos.gather(1, labels.unsqueeze(1))
            # Clamp, because sqrt has an infinite gradient at 0
            sin = (1 - target.square()).clamp(min=1e-7).sqrt()
            # cos(theta + m), expanded to avoid acos and its unstable gradient
            with_margin = target * math.cos(self.margin) - sin * math.sin(self.margin)
            # Past theta = pi - m, cos(theta + m) would start rising again
            with_margin = torch.where(target > -math.cos(self.margin), with_margin,
                                      target - self.margin * math.sin(self.margin))
            logits = self.scale * cos.scatter(1, labels.unsqueeze(1), with_margin)
            return F.cross_entropy(logits, labels), cos.detach()
