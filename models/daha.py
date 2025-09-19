"""
DAHA: Vision-to-Multi-Channel Transformer Network
Main model implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torchvision import models

from .attention_modules import SelfAttention, WSA
from .frequency_modules import DADCT
from .fusion_modules import TreeAttentionFusionBlock, Classifier2D
from utils.common import PreNorm, PreNorm2, FeedForward, default_conv


class DAHA(nn.Module):
    """DAHA feature extraction backbone."""

    def __init__(self, config):
        super(DAHA, self).__init__()

        conv = default_conv
        image_size = config.image_size
        self.n_feats = config.n_feats
        self.token_size = config.token_size

        # Spatial branch - ResNet-50 backbone
        resnet = models.resnet50(weights='IMAGENET1K_V1')
        self.spatial_branch = nn.Sequential(*list(resnet.children())[:-2])
        self.spatial_conv = nn.Conv2d(2048, config.n_feats, kernel_size=1)

        # Upsample spatial features to match frequency features
        self.upsample = nn.Upsample(
            size=image_size, mode='bilinear', align_corners=False
        )

        # Frequency branch
        image_height, image_width = image_size
        self.DADCT = DADCT(size=image_height)
        self.cnn_branch = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=config.n_feats, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )

        # Transformer components
        self.embedding_dim = config.n_feats * (config.token_size ** 2)
        self.linear_encoding = nn.Linear(self.embedding_dim, self.embedding_dim)

        hidden_dim = self.embedding_dim * config.expansion_ratio
        dim_head = self.embedding_dim // config.n_heads

        # Multi-head self-attention blocks
        self.mhsa_block = nn.ModuleList([
            nn.ModuleList([
                PreNorm(
                    self.embedding_dim,
                    SelfAttention(self.embedding_dim, config.n_heads, dim_head, config.dropout_rate)
                ),
                PreNorm(
                    self.embedding_dim,
                    FeedForward(self.embedding_dim, hidden_dim, config.dropout_rate)
                ),
            ]) for _ in range(config.n_layers // 2)
        ])

        # Cross-scale dual attention blocks
        self.csar_block = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(self.embedding_dim * 2),
                    nn.Linear(self.embedding_dim * 2, self.embedding_dim // 2),
                    nn.GELU(),
                    nn.Linear(self.embedding_dim // 2, self.embedding_dim // 2)
                ),
                PreNorm2(
                    self.embedding_dim // 2,
                    WSA(self.embedding_dim // 2, config.n_heads // 2, dim_head, config.dropout_rate)
                ),
                PreNorm2(
                    self.embedding_dim // 2,
                    WSA(self.embedding_dim // 2, config.n_heads // 2, dim_head, config.dropout_rate)
                ),
                nn.Sequential(
                    nn.LayerNorm(self.embedding_dim // 2),
                    nn.Linear(self.embedding_dim // 2, self.embedding_dim // 2),
                    nn.GELU(),
                    nn.Linear(self.embedding_dim // 2, self.embedding_dim * 2)
                ),
                PreNorm(
                    self.embedding_dim,
                    FeedForward(self.embedding_dim, hidden_dim, config.dropout_rate)
                )
            ]) for _ in range(config.n_layers // 2)
        ])

        # Fusion blocks
        self.fusion_block = nn.ModuleList([
            TreeAttentionFusionBlock(config.n_feats * 2)
            for _ in range(config.n_fusionblocks)
        ])

        self.conv_last = conv(config.n_feats * 2, config.n_feats, 3)

    def forward(self, x):
        """Forward pass through DAHA backbone."""
        h, w = x.shape[-2:]

        # Spatial branch processing
        x_spatial = self.spatial_branch(x)
        x_spatial = self.spatial_conv(x_spatial)
        x_spatial = self.upsample(x_spatial)

        # Frequency branch processing
        x_frequency = self.DADCT(x)
        x_frequency = self.cnn_branch(x_frequency)

        # Tokenize frequency features
        x_tkn = F.unfold(x_frequency, self.token_size, stride=self.token_size)
        x_tkn = rearrange(x_tkn, 'b d t -> b t d')
        x_tkn = self.linear_encoding(x_tkn) + x_tkn

        # Process through transformer blocks
        for i in range(len(self.mhsa_block)):
            # Multi-head self-attention
            x_tkn = self.mhsa_block[i][0](x_tkn) + x_tkn
            x_tkn = self.mhsa_block[i][1](x_tkn) + x_tkn

            # Information-guided sorting and splitting
            std_deviation = torch.std(x_tkn, dim=-1)
            sorted_indices = torch.argsort(std_deviation, descending=True)
            sorted_indices_expanded = sorted_indices.unsqueeze(-1).expand_as(x_tkn)
            x_tkn_sorted = torch.gather(x_tkn, 1, sorted_indices_expanded)

            split_index = x_tkn.shape[-1] // 2
            x_tkn_a, x_tkn_b = torch.split(x_tkn_sorted, split_index, dim=-1)

            # Cross-scale processing
            x_tkn_b = rearrange(x_tkn_b, 'b t d -> b d t')
            x_tkn_b = F.fold(x_tkn_b, (h, w), self.token_size, stride=self.token_size)
            x_tkn_b = F.unfold(x_tkn_b, self.token_size * 2, stride=self.token_size)
            x_tkn_b = rearrange(x_tkn_b, 'b d t -> b t d')

            # Cross-scale dual attention
            x_tkn_b = self.csar_block[i][0](x_tkn_b)
            _x_tkn_a, _x_tkn_b = x_tkn_a, x_tkn_b
            x_tkn_a = self.csar_block[i][1](x_tkn_a, _x_tkn_b) + x_tkn_a
            x_tkn_b = self.csar_block[i][2](x_tkn_b, _x_tkn_a) + x_tkn_b
            x_tkn_b = self.csar_block[i][3](x_tkn_b)

            # Restore token dimensions
            x_tkn_b = rearrange(x_tkn_b, 'b t d -> b d t')
            x_tkn_b = F.fold(x_tkn_b, (h, w), self.token_size * 2, stride=self.token_size)
            x_tkn_b = F.unfold(x_tkn_b, self.token_size, stride=self.token_size)
            x_tkn_b = rearrange(x_tkn_b, 'b d t -> b t d')

            # Concatenate and process
            x_tkn = torch.cat((x_tkn_a, x_tkn_b), -1)
            x_tkn = self.csar_block[i][4](x_tkn) + x_tkn

        # Reconstruct feature maps
        x_frequency = rearrange(x_tkn, 'b t d -> b d t')
        x_frequency = F.fold(x_frequency, (h, w), self.token_size, stride=self.token_size)

        # Feature fusion
        f = self.fusion_block[0](x_spatial, x_frequency)
        for i in range(1, len(self.fusion_block)):
            f = self.fusion_block[i](f, x_frequency)

        x = self.conv_last(f)
        return x


class DAHANet(nn.Module):
    """Complete DAHA Network with classification head."""

    def __init__(self, config):
        super(DAHANet, self).__init__()

        # Clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Feature extraction backbone
        self.features_DAHA = DAHA(config)

        # Classification head
        image_height, image_width = config.image_size
        self.classifier = Classifier2D(
            dim_in=config.n_feats * image_width * image_height,
            num_classes=config.num_classes
        )

    def forward(self, x):
        """
        Forward pass through complete network.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            Class logits
        """
        # Extract features
        combined_features = self.features_DAHA(x)

        # Classify
        logits = self.classifier(combined_features.view(x.size(0), -1))

        return logits