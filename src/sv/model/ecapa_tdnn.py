"""ECAPA-TDNN speaker encoder (Desplanques et al., 2020)."""

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Conv1d -> ReLU -> BatchNorm, keeping the number of frames."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation,
                                padding=dilation * (kernel_size - 1) // 2),
            nn.ReLU(),
            nn.BatchNorm1d(out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, in_channels, T) -> (B, out_channels, T)"""
        return self.layers(x)


class Res2Conv(nn.Module):
    """Dilated convolutions over channel groups, each feeding the next."""

    def __init__(self, channels: int, kernel_size: int, dilation: int,
                 groups: int = 8) -> None:
        super().__init__()
        if channels % groups:
            raise ValueError(f"{channels} channels do not split into {groups} groups")
        self.groups = groups
        width = channels // groups
        
        self.convs = nn.ModuleList(
            ConvBlock(width, width, kernel_size, dilation) for _ in range(groups - 1) # First group has no convolution
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T) -> (B, C, T)"""
        x_groups = list(torch.tensor_split(x, sections=self.groups, dim=1))
        for n, conv in enumerate(self.convs):
            if n == 0: # Second group (first conv) does not use previous output
                x_groups[n+1] = conv(x_groups[n+1])
            else:
                x_groups[n+1] = conv(x_groups[n] + x_groups[n+1])

        return torch.cat(x_groups,dim=1)


class SqueezeExcitation(nn.Module):
    """Scale each channel by a gain computed from the whole clip."""

    def __init__(self, channels: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.gain = nn.Sequential(
            nn.Linear(channels, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T) -> (B, C, T)"""
        gain = self.gain(x.mean(dim=2))
        return x * gain.unsqueeze(dim=2)


class SERes2Block(nn.Module):
    """1x1 conv -> Res2Conv -> 1x1 conv -> SE, plus a residual connection."""

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            ConvBlock(channels, channels),
            Res2Conv(channels, kernel_size, dilation),
            ConvBlock(channels, channels),
            SqueezeExcitation(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T) -> (B, C, T)"""
        return x + self.layers(x)


class AttentiveStatsPooling(nn.Module):
    """Attention-weighted mean and standard deviation over time."""

    def __init__(self, channels: int, bottleneck: int = 128) -> None:
        super().__init__()
        # Input is each frame plus the clip's mean and std
        self.attention = nn.Sequential(
            nn.Conv1d(3 * channels, bottleneck, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(bottleneck, channels, kernel_size=1),
            nn.Softmax(dim=2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, T) -> (B, 2C)"""
        std_time, mean_time = torch.std_mean(x, dim=2, keepdim=True, correction=0)
        pooled = torch.cat((x,mean_time.expand_as(x),std_time.expand_as(x)),dim=1)
        weights = self.attention(pooled)
        mean_weighted = (weights * x).sum(dim=2, keepdim=True)
        var_weighted = (weights * (x - mean_weighted).square()).sum(dim=2, keepdim=True)
        std_weighted = var_weighted.clamp(min=1e-7).sqrt()
        return torch.cat((mean_weighted, std_weighted), dim=1).squeeze(2)


class EcapaTdnn(nn.Module):
    """Map log-mel features to one speaker embedding per clip."""

    def __init__(self, n_mels: int = 80, channels: int = 512,
                 pooled_channels: int = 1536, embed_dim: int = 192) -> None:
        super().__init__()
        self.input_conv = ConvBlock(n_mels, channels, kernel_size=5)
        self.blocks = nn.ModuleList(
            SERes2Block(channels, kernel_size=3, dilation=d) for d in (2, 3, 4)
        )
        self.aggregate = nn.Sequential(
            nn.Conv1d(3 * channels, pooled_channels, kernel_size=1),
            nn.ReLU(),
        )
        self.pool = AttentiveStatsPooling(pooled_channels)
        self.embed = nn.Sequential(
            nn.BatchNorm1d(2 * pooled_channels),
            nn.Linear(2 * pooled_channels, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """(B, n_mels, T) -> (B, embed_dim)"""
        x = self.input_conv(features)
        outputs = []
        for block in self.blocks:
            x = block(x)
            outputs.append(x)
        x = self.aggregate(torch.cat(outputs, dim=1))
        return self.embed(self.pool(x))
