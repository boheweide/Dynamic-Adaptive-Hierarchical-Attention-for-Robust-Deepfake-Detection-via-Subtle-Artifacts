"""
Frequency domain processing modules for V2MCT Network.
"""

import torch
import torch.nn as nn
import numpy as np


def DCT_mat(size):
    """Generate DCT transformation matrix."""
    m = [[(np.sqrt(1. / size) if i == 0 else np.sqrt(2. / size)) *
          np.cos((j + 0.5) * np.pi * i / size) for j in range(size)]
         for i in range(size)]
    return np.array(m)


def norm_sigma(x):
    """Normalization function using sigmoid."""
    return 2. * torch.sigmoid(x) - 1.


def generate_filter(start, end, size):
    """Generate frequency filter matrix."""
    return [[0. if i + j > end or i + j <= start else 1.
             for j in range(size)] for i in range(size)]


class DynamicDCT(nn.Module):
    """Dynamic Discrete Cosine Transform module."""

    def __init__(self, size):
        super(DynamicDCT, self).__init__()
        self.size = size
        self.dynamic_matrix = nn.Parameter(
            torch.tensor(DCT_mat(size)).float(), requires_grad=True
        )

    def forward(self, x):
        """Apply dynamic DCT transformation."""
        DCT_matrix = self.dynamic_matrix
        DCT_matrix_T = torch.transpose(DCT_matrix, 0, 1)
        x_freq = DCT_matrix @ x @ DCT_matrix_T
        return x_freq


class AdaptiveFilter(nn.Module):
    """Adaptive frequency filter module."""

    def __init__(self, size, band_start, band_end, use_learnable=True, norm=False):
        super(AdaptiveFilter, self).__init__()
        self.use_learnable = use_learnable

        # Base filter
        self.base = nn.Parameter(
            torch.tensor(generate_filter(band_start, band_end, size)),
            requires_grad=False
        )

        # Adaptive parameters
        if self.use_learnable:
            self.adaptive_params = nn.Parameter(
                torch.randn(size, size), requires_grad=True
            )

        self.norm = norm
        if norm:
            self.ft_num = nn.Parameter(
                torch.sum(torch.tensor(generate_filter(band_start, band_end, size))),
                requires_grad=False
            )

    def forward(self, x):
        """Apply adaptive filtering."""
        if self.use_learnable:
            filt = self.base + norm_sigma(self.adaptive_params)
        else:
            filt = self.base

        if self.norm:
            y = x * filt / self.ft_num
        else:
            y = x * filt
        return y


class ConvFilter(nn.Module):
    """Convolutional filter module."""

    def __init__(self, in_channels, out_channels):
        super(ConvFilter, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            padding=1, stride=1, bias=False
        )
        nn.init.xavier_uniform_(self.conv.weight)

    def forward(self, x):
        return self.conv(x)


class DADCT(nn.Module):
    """Frequency Analysis and Decomposition Head."""

    def __init__(self, size):
        super(DADCT, self).__init__()

        # Dynamic DCT module
        self.dynamic_DCT = DynamicDCT(size)

        # Adaptive filters for different frequency bands
        self.low_filter = AdaptiveFilter(size, 0, size // 2.82)
        self.middle_filter = AdaptiveFilter(size, size // 2.82, size // 2)
        self.high_filter = AdaptiveFilter(size, size // 2, size * 2)
        self.all_filter = AdaptiveFilter(size, 0, size * 2)

        # Convolutional filter to combine multi-band outputs
        self.conv_filter = ConvFilter(in_channels=12, out_channels=3)

    def forward(self, x):
        """
        Forward pass through FAD head.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            Frequency domain processed features
        """
        # Apply DCT transformation
        x_freq = self.dynamic_DCT(x)

        # Apply adaptive filters to different frequency bands
        y_list = []
        y_list.append(self.low_filter(x_freq))
        y_list.append(self.middle_filter(x_freq))
        y_list.append(self.high_filter(x_freq))
        y_list.append(self.all_filter(x_freq))

        # Concatenate filtered outputs
        y_freq = torch.cat(y_list, dim=1)

        # Apply convolutional filter
        out = self.conv_filter(y_freq)

        return out