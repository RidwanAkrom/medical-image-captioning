"""
src/models/encoder.py
======================
CNN visual encoder implementations for the Medical Image Captioning project.

All encoders are pretrained on ImageNet and frozen during training.

Supported encoders:
    - ResNet101 (``get_resnet101_cnn``)           — used by ResNet+LSTM / ResNet+Transformer
    - EfficientNetV2-M (``get_efficientnet_cnn``) — used by EfficientNet+LSTM / EfficientNet+Transformer
    - YOLOv11n backbone (``YOLOExtractor``)        — used by YOLO+LSTM / YOLO+Transformer

CNN-LSTM integration encoder:
    - ``CNNLSTMEncoder``  — projects CNN features and produces LSTM initial states

Transformer integration encoder:
    - ``TransformerEncoderBlock``  — projects CNN features through self-attention

Note on feature dimensions:
    - ResNet101:       output (batch, 2048, 7, 7) → reshaped to (batch, 49, 2048)
    - EfficientNetV2-M: output (batch, 1280, 7, 7) → reshaped to (batch, 49, 1280)
    - YOLOv11n:        output (batch, 256, 7, 7) → reshaped to (batch, 49, 256)
"""

import math

import torch
import torch.nn as nn
import torchvision.models as models

from configs.config import (
    EMBED_DIM,
    FF_DIM,
    NUM_HEADS_ENCODER,
    NUM_HEADS_YOLO,
    RESNET101_FEATURE_DIM,
    EFFICIENTNET_FEATURE_DIM,
    YOLO_FEATURE_DIM,
    YOLO_MODEL_PATH,
)


# =============================================================================
# 1. ResNet101 Feature Extractor
# =============================================================================

def get_resnet101_cnn() -> nn.Sequential:
    """Create a pretrained, frozen ResNet101 feature extractor.

    Removes the global average pooling and fully-connected layers so the
    spatial feature maps are preserved.

    Output shape: ``(batch, 2048, 7, 7)`` for 224×224 input images.

    Returns:
        nn.Sequential: Frozen ResNet101 feature extractor.
    """
    resnet = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
    # Remove avgpool and fc layers (equivalent to include_top=False)
    modules = list(resnet.children())[:-2]
    cnn = nn.Sequential(*modules)
    # Freeze all parameters
    for param in cnn.parameters():
        param.requires_grad = False
    cnn.eval()
    return cnn


# =============================================================================
# 2. EfficientNetV2-M Feature Extractor
# =============================================================================

def get_efficientnet_cnn() -> nn.Module:
    """Create a pretrained, frozen EfficientNetV2-M feature extractor.

    Uses only the ``features`` attribute of EfficientNetV2-M, which excludes
    the adaptive average pooling and classification head.

    Output shape: ``(batch, 1280, 7, 7)`` for 224×224 input images.

    Returns:
        nn.Module: Frozen EfficientNetV2-M feature extractor.
    """
    effnet = models.efficientnet_v2_m(
        weights=models.EfficientNet_V2_M_Weights.IMAGENET1K_V1
    )
    # features is the convolutional backbone without pooling/classifier
    cnn = effnet.features
    # Freeze all parameters
    for param in cnn.parameters():
        param.requires_grad = False
    cnn.eval()
    return cnn


# =============================================================================
# 3. YOLOv11n Backbone Feature Extractor
# =============================================================================

class YOLOExtractor(nn.Module):
    """YOLOv11n backbone used as a frozen image feature extractor.

    Extracts spatial feature maps from the YOLOv11n classification model.
    The classification head is removed; only the backbone (all layers except
    the last child) is retained.

    Output shape: ``(batch, 49, 256)`` for 224×224 input images.

    Args:
        model_name: Path or name of the YOLO model file.
                    Defaults to the value in config.py.
        freeze_weights: If True, freezes all backbone parameters.

    Note:
        Requires the ``ultralytics`` package.
        The model file (e.g. ``yolo11n-cls.pt``) must be available locally.
        It is excluded from the repository — see README.md for download instructions.
    """

    def __init__(
        self,
        model_name: str = YOLO_MODEL_PATH,
        freeze_weights: bool = True
    ):
        super().__init__()
        from ultralytics import YOLO
        full_model = YOLO(model_name)
        # Remove the classification head (last module)
        self.features = nn.Sequential(
            *list(full_model.model.model.children())[:-1]
        )
        if freeze_weights:
            for param in self.features.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input image tensor of shape ``(batch, 3, H, W)``.

        Returns:
            Feature tensor of shape ``(batch, 49, 256)``.
        """
        out = self.features(x)          # (batch, 256, 7, 7)
        b, c, h, w = out.size()
        out = out.view(b, c, -1)        # (batch, 256, 49)
        out = out.permute(0, 2, 1)      # (batch, 49, 256)
        return out


# =============================================================================
# 4. CNN-LSTM Encoder  (ResNet + LSTM architecture)
# =============================================================================

class CNNLSTMEncoder(nn.Module):
    """Projects CNN spatial features and encodes them into LSTM initial states.

    Processes the flattened spatial feature sequence through:
        1. A linear projection: ``cnn_feature_dim → embed_dim`` with ReLU
        2. A single-layer LSTM that returns the final hidden and cell states

    The final hidden state (h) and cell state (c) are used to initialize the
    LSTMDecoder.

    Args:
        embed_dim: Embedding dimension for the projection and LSTM hidden size.
        cnn_feature_dim: Channel dimension of the CNN spatial features.
            - ResNet101:        2048 (default)
            - EfficientNetV2-M: 1280

    Input shape:  ``(batch, 49, cnn_feature_dim)``
    Output:       ``h (batch, embed_dim)``, ``c (batch, embed_dim)``
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        cnn_feature_dim: int = RESNET101_FEATURE_DIM
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.projection = nn.Linear(cnn_feature_dim, embed_dim)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=embed_dim,
            num_layers=1,
            batch_first=True
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: CNN spatial features of shape ``(batch, seq_len, cnn_feature_dim)``.

        Returns:
            Tuple ``(h, c)`` where each has shape ``(batch, embed_dim)``.
        """
        x = self.relu(self.projection(x))  # (batch, seq_len, embed_dim)
        _, (h, c) = self.lstm(x)           # h, c: (1, batch, embed_dim)
        h = h.squeeze(0)                   # (batch, embed_dim)
        c = c.squeeze(0)                   # (batch, embed_dim)
        return h, c


# =============================================================================
# 5. Transformer Encoder Block  (ResNet / EfficientNet + Transformer)
# =============================================================================

class TransformerEncoderBlock(nn.Module):
    """Transformer encoder block for processing CNN image features.

    Architecture (applied to CNN spatial features):
        1. LayerNorm on the raw CNN features
        2. Linear projection (cnn_feature_dim → embed_dim) with ReLU
        3. Multi-head self-attention on the projected features
        4. Residual connection + LayerNorm

    Args:
        embed_dim: Output embedding dimension.
        dense_dim: Feed-forward (projection) intermediate dimension.
        num_heads: Number of attention heads in the self-attention layer.
        cnn_feature_dim: Input CNN feature channel dimension.
            - ResNet101:        2048 (default)
            - EfficientNetV2-M: 1280

    Input shape:  ``(batch, 49, cnn_feature_dim)``
    Output shape: ``(batch, 49, embed_dim)``
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        dense_dim: int = FF_DIM,
        num_heads: int = NUM_HEADS_ENCODER,
        cnn_feature_dim: int = RESNET101_FEATURE_DIM
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.dense_dim = dense_dim
        self.num_heads = num_heads

        self.layernorm_1 = nn.LayerNorm(cnn_feature_dim)
        self.dense_1 = nn.Linear(cnn_feature_dim, embed_dim)
        self.relu = nn.ReLU()

        self.attention_1 = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True
        )
        self.layernorm_2 = nn.LayerNorm(embed_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: CNN spatial features of shape
                    ``(batch, 49, cnn_feature_dim)``.

        Returns:
            Encoded feature tensor of shape ``(batch, 49, embed_dim)``.
        """
        x = self.layernorm_1(inputs)
        x = self.relu(self.dense_1(x))         # (batch, 49, embed_dim)
        attn_out, _ = self.attention_1(x, x, x)  # self-attention
        out = self.layernorm_2(x + attn_out)      # residual + norm
        return out


# =============================================================================
# 6. YOLO Transformer Encoder Block  (YOLO + Transformer architecture)
# =============================================================================

class YOLOTransformerEncoderBlock(nn.Module):
    """Transformer encoder block for processing YOLO backbone features.

    Projects the 256-channel YOLO features to ``embed_dim``, then applies
    self-attention with a feed-forward network.

    Architecture:
        Self-attention → residual + LayerNorm → FFN → residual + LayerNorm

    Args:
        embed_dim: Output embedding dimension.
        dense_dim: Feed-forward intermediate dimension.
        num_heads: Number of attention heads.
        dropout: Dropout probability.

    Input shape:  ``(batch, 49, embed_dim)`` (after projection)
    Output shape: ``(batch, 49, embed_dim)``
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        dense_dim: int = FF_DIM,
        num_heads: int = NUM_HEADS_YOLO,
        dropout: float = 0.3
    ):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dense_dim),
            nn.ReLU(),
            nn.Linear(dense_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature tensor of shape ``(batch, seq_len, embed_dim)``.

        Returns:
            Encoded tensor of shape ``(batch, seq_len, embed_dim)``.
        """
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x
