"""
Fusion modules for V2MCT Network.
"""

import torch
import torch.nn as nn


class TreeAttentionFusionBlock(nn.Module):
    """Tree-structured attention fusion block."""

    def __init__(self, in_channels):
        super(TreeAttentionFusionBlock, self).__init__()
        self.conv = nn.Conv2d(
            in_channels, in_channels, kernel_size=1, stride=1, padding=0
        )

        # Attention mechanism: generate weights through convolution and Sigmoid
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        """
        Forward pass of tree attention fusion.

        Args:
            x1: First input tensor (spatial features)
            x2: Second input tensor (frequency features)

        Returns:
            Fused features with tree attention applied
        """
        # Concatenate spatial and frequency features
        x = torch.cat((x1, x2), dim=1)

        # Calculate attention weights
        attention_weights = self.attention(x)

        # Apply attention weights
        x = x * attention_weights

        # Calculate standard deviation of concatenated features
        std_deviation = torch.std(x, dim=1, keepdim=True)

        # Sort by standard deviation (information content)
        sorted_indices = torch.argsort(std_deviation, descending=True, dim=1)

        # Expand indices to match feature dimensions
        sorted_indices_expanded = sorted_indices.expand(-1, x.size(1), x.size(2), x.size(3))

        # Reorder features based on information content
        x_sorted = torch.gather(x, 1, sorted_indices_expanded)

        # Process sorted features to simulate tree search path updates
        x = self.conv(x_sorted)

        return x


class Classifier2D(nn.Module):
    """2D Classifier for final prediction."""

    def __init__(self, dim_in, num_classes, dropout_rate=0.0):
        super(Classifier2D, self).__init__()
        self.projection = nn.Linear(dim_in, num_classes, bias=True)

        if dropout_rate > 0.0:
            self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        """
        Forward pass through classifier.

        Args:
            x: Input features (flattened)

        Returns:
            Class logits
        """
        if hasattr(self, "dropout"):
            x = self.dropout(x)
        x = self.projection(x)
        return x