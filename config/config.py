"""
Configuration module for DAHA Network.
"""


class Config:
    """Configuration class for DAHA model parameters."""

    def __init__(self,
                 image_size=(224, 224),
                 n_feats=32,
                 n_heads=4,
                 n_layers=2,
                 token_size=3,
                 dropout_rate=0.1,
                 expansion_ratio=1,
                 n_fusionblocks=1,
                 num_classes=2,
                 rgb_range=255,
                 n_colors=3):
        """
        Initialize configuration parameters.

        Args:
            image_size (tuple): Input image size (height, width)
            n_feats (int): Number of feature channels
            n_heads (int): Number of attention heads
            n_layers (int): Number of transformer layers
            token_size (int): Size of image tokens
            dropout_rate (float): Dropout probability
            expansion_ratio (int): MLP expansion ratio in transformer
            n_fusionblocks (int): Number of fusion blocks
            num_classes (int): Number of output classes
            rgb_range (int): RGB value range
            n_colors (int): Number of input color channels
        """
        self.image_size = image_size
        self.n_feats = n_feats
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.token_size = token_size
        self.dropout_rate = dropout_rate
        self.expansion_ratio = expansion_ratio
        self.n_fusionblocks = n_fusionblocks
        self.num_classes = num_classes
        self.rgb_range = rgb_range
        self.n_colors = n_colors

    def __repr__(self):
        """String representation of configuration."""
        config_str = "DAHA Configuration:\n"
        for key, value in self.__dict__.items():
            config_str += f"  {key}: {value}\n"
        return config_str