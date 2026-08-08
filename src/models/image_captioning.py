"""
src/models/image_captioning.py
================================
Complete image captioning model definitions for all six experimental architectures.

Each class integrates a CNN/backbone encoder with a language decoder:

    ┌──────────────────────────────────────────────────────────────────┐
    │  Architecture              │  Class                              │
    ├──────────────────────────────────────────────────────────────────┤
    │  ResNet101 + LSTM          │  ImageCaptioningModelLSTM           │
    │  ResNet101 + Transformer   │  ImageCaptioningModelTransformer    │
    │  EfficientNetV2-M + LSTM   │  ImageCaptioningModelLSTM           │  ← same class, different cnn_feature_dim
    │  EfficientNetV2-M + Transformer │ ImageCaptioningModelTransformer │  ← same class, different cnn_feature_dim
    │  YOLO + LSTM               │  YOLOCaptioningModelLSTM            │
    │  YOLO + Transformer        │  YOLOCaptioningModelTransformer     │
    └──────────────────────────────────────────────────────────────────┘

The final / best-performing model identified in this project is:
    ResNet101 + LSTM  →  ImageCaptioningModelLSTM

Usage example::

    from src.models.encoder import get_resnet101_cnn, CNNLSTMEncoder
    from src.models.decoder import LSTMDecoder
    from src.models.image_captioning import ImageCaptioningModelLSTM
    from configs.config import EMBED_DIM, VOCAB_SIZE

    cnn = get_resnet101_cnn()
    encoder = CNNLSTMEncoder(embed_dim=EMBED_DIM, cnn_feature_dim=2048)
    decoder = LSTMDecoder(vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM)

    model = ImageCaptioningModelLSTM(cnn_model=cnn, encoder=encoder, decoder=decoder)
    model = model.to(device)
"""

import torch
import torch.nn as nn

from configs.config import VOCAB_SIZE, EMBED_DIM, RESNET101_FEATURE_DIM, YOLO_FEATURE_DIM


# =============================================================================
# 1. Image Captioning Model — LSTM Decoder
#    Used by: ResNet101 + LSTM  |  EfficientNetV2-M + LSTM
# =============================================================================

class ImageCaptioningModelLSTM(nn.Module):
    """Image captioning model with a CNN encoder and LSTM decoder.

    Pipeline:
        Image
        → CNN feature extractor  (pretrained, frozen)
        → Reshape to spatial sequence  ``(batch, 49, cnn_feature_dim)``
        → CNNLSTMEncoder  → ``(h, c)``
        → LSTMDecoder     → logits ``(batch, seq_len, vocab_size)``

    Compatible with:
        - ResNet101 + LSTM   (cnn_feature_dim=2048)
        - EfficientNetV2-M + LSTM  (cnn_feature_dim=1280)

    Args:
        cnn_model: Frozen CNN feature extractor (ResNet101 or EfficientNetV2-M).
        encoder: CNNLSTMEncoder instance.
        decoder: LSTMDecoder instance.
        cnn_feature_dim: Number of channels in CNN spatial output.

    Note:
        The CNN is always kept in eval mode (frozen BatchNorm statistics).
    """

    def __init__(
        self,
        cnn_model: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        cnn_feature_dim: int = RESNET101_FEATURE_DIM
    ):
        super().__init__()
        self.cnn_model = cnn_model
        self.encoder = encoder
        self.decoder = decoder
        self.cnn_feature_dim = cnn_feature_dim

    def forward(self, images: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        """Forward pass (teacher forcing during training).

        Args:
            images:   Input images ``(batch, 3, H, W)``.
            captions: Input token indices ``(batch, seq_len)``.
                      Typically all tokens except the last (teacher forcing).

        Returns:
            Logits ``(batch, seq_len, vocab_size)``.
        """
        # 1. Extract CNN features (frozen — no gradients)
        with torch.no_grad():
            self.cnn_model.eval()
            img_features = self.cnn_model(images)  # (batch, C, 7, 7)

        # 2. Reshape to sequence: (batch, C, 7, 7) → (batch, 49, C)
        b = img_features.size(0)
        img_features = img_features.view(b, self.cnn_feature_dim, -1).permute(0, 2, 1)

        # 3. Encode → initial LSTM states
        h, c = self.encoder(img_features)

        # 4. Decode
        logits, _, _ = self.decoder(captions, h, c)
        return logits


# =============================================================================
# 2. Image Captioning Model — Transformer Decoder
#    Used by: ResNet101 + Transformer  |  EfficientNetV2-M + Transformer
# =============================================================================

class ImageCaptioningModelTransformer(nn.Module):
    """Image captioning model with a CNN encoder and Transformer decoder.

    Pipeline:
        Image
        → CNN feature extractor  (pretrained, frozen)
        → Reshape to spatial sequence  ``(batch, 49, cnn_feature_dim)``
        → TransformerEncoderBlock  → ``(batch, 49, embed_dim)``
        → TransformerDecoderBlock  → logits ``(batch, seq_len, vocab_size)``

    Compatible with:
        - ResNet101 + Transformer     (cnn_feature_dim=2048)
        - EfficientNetV2-M + Transformer  (cnn_feature_dim=1280)

    Args:
        cnn_model: Frozen CNN feature extractor (ResNet101 or EfficientNetV2-M).
        encoder: TransformerEncoderBlock instance.
        decoder: TransformerDecoderBlock instance.
        cnn_feature_dim: Number of channels in CNN spatial output.
    """

    def __init__(
        self,
        cnn_model: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        cnn_feature_dim: int = RESNET101_FEATURE_DIM
    ):
        super().__init__()
        self.cnn_model = cnn_model
        self.encoder = encoder
        self.decoder = decoder
        self.cnn_feature_dim = cnn_feature_dim

    def forward(self, images: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        """Forward pass (teacher forcing during training).

        Args:
            images:   Input images ``(batch, 3, H, W)``.
            captions: Input token indices ``(batch, seq_len)``.

        Returns:
            Logits ``(batch, seq_len, vocab_size)``.
        """
        # 1. Extract CNN features (frozen)
        with torch.no_grad():
            self.cnn_model.eval()
            img_features = self.cnn_model(images)  # (batch, C, 7, 7)

        # 2. Reshape to sequence
        b = img_features.size(0)
        img_features = img_features.view(b, self.cnn_feature_dim, -1).permute(0, 2, 1)

        # 3. Transformer encode
        encoder_out = self.encoder(img_features)  # (batch, 49, embed_dim)

        # 4. Transformer decode (with padding mask)
        key_padding_mask = (captions == 0)  # True where token == padding
        preds = self.decoder(captions, encoder_out, key_padding_mask)
        return preds


# =============================================================================
# 3. YOLO + LSTM Image Captioning Model
# =============================================================================

class YOLOCaptioningModelLSTM(nn.Module):
    """Image captioning model with YOLO backbone and LSTM decoder.

    Pipeline:
        Image
        → YOLOExtractor  → ``(batch, 49, 256)``
        → LSTMEncoder    → ``(h, c)``  (with Linear projection 256 → embed_dim)
        → LSTMDecoder    → logits ``(batch, seq_len, vocab_size)``

    Args:
        extractor_model: YOLOExtractor instance (frozen backbone).
        encoder: LSTMEncoder instance (projects 256 → embed_dim).
        decoder: LSTMDecoder instance.
        padding_idx: Index of the padding token (default: 0).
    """

    def __init__(
        self,
        extractor_model: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        padding_idx: int = 0
    ):
        super().__init__()
        self.extractor_model = extractor_model
        self.encoder = encoder
        self.decoder = decoder
        self.padding_idx = padding_idx
        self.criterion = nn.CrossEntropyLoss(reduction='none')

    def forward(self, images: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            images:   Input images ``(batch, 3, H, W)``.
            captions: Input token indices ``(batch, seq_len)``.

        Returns:
            Logits ``(batch, seq_len, vocab_size)``.
        """
        img_features = self.extractor_model(images)     # (batch, 49, 256)
        h, c = self.encoder(img_features)               # h, c: (1, batch, embed_dim)
        predictions, _, _ = self.decoder(captions, h, c)
        return predictions

    def calculate_loss(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        """Masked cross-entropy loss (ignores padding positions).

        Args:
            y_true: Target indices ``(batch, seq_len)``.
            y_pred: Logits ``(batch, seq_len, vocab_size)``.

        Returns:
            Scalar loss tensor.
        """
        mask = (y_true != self.padding_idx).float()
        loss_ = self.criterion(y_pred.reshape(-1, y_pred.size(-1)), y_true.reshape(-1))
        loss_ = loss_.view(y_true.size())
        loss_ *= mask
        return torch.sum(loss_) / torch.sum(mask)

    def calculate_accuracy(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        """Masked token-level accuracy.

        Args:
            y_true: Target indices ``(batch, seq_len)``.
            y_pred: Logits ``(batch, seq_len, vocab_size)``.

        Returns:
            Scalar accuracy tensor.
        """
        mask = (y_true != self.padding_idx)
        y_pred_idx = torch.argmax(y_pred, dim=-1)
        correct = (y_true == y_pred_idx) & mask
        return torch.sum(correct.float()) / torch.sum(mask.float())


# =============================================================================
# 4. YOLO + Transformer Image Captioning Model
# =============================================================================

class YOLOCaptioningModelTransformer(nn.Module):
    """Image captioning model with YOLO backbone and Transformer decoder.

    Pipeline:
        Image
        → YOLOExtractor             → ``(batch, 49, 256)``
        → Linear projection + ReLU → ``(batch, 49, embed_dim)``
        → YOLOTransformerEncoderBlock → ``(batch, 49, embed_dim)``
        → YOLOTransformerDecoderBlock → logits ``(batch, seq_len, vocab_size)``

    Args:
        extractor: YOLOExtractor instance (frozen backbone).
        encoder: YOLOTransformerEncoderBlock instance.
        decoder: YOLOTransformerDecoderBlock instance.
        vocab_size: Total vocabulary size.
        embed_dim: Model embedding dimension.
        padding_idx: Index of the padding token.
    """

    def __init__(
        self,
        extractor: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = EMBED_DIM,
        padding_idx: int = 0
    ):
        super().__init__()
        self.extractor = extractor
        self.encoder = encoder
        self.decoder = decoder
        self.padding_idx = padding_idx
        self.criterion = nn.CrossEntropyLoss(ignore_index=padding_idx)

        # Projection: YOLO output (256) → embed_dim (512)
        self.feature_projection = nn.Linear(YOLO_FEATURE_DIM, embed_dim)
        self.relu = nn.ReLU()

    def forward(self, images: torch.Tensor, captions: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            images:   Input images ``(batch, 3, H, W)``.
            captions: Input token indices ``(batch, seq_len)``.

        Returns:
            Logits ``(batch, seq_len, vocab_size)``.
        """
        # 1. Extract YOLO features: (batch, 49, 256)
        img_feats = self.extractor(images)
        # 2. Project to embed_dim: (batch, 49, embed_dim)
        img_feats = self.relu(self.feature_projection(img_feats))
        # 3. Transformer encode
        enc_feats = self.encoder(img_feats)
        # 4. Transformer decode
        logits = self.decoder(captions, enc_feats)
        return logits
