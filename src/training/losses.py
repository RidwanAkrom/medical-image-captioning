"""
src/training/losses.py
=======================
Loss function utilities for the Medical Image Captioning project.

Most models use PyTorch's built-in ``nn.CrossEntropyLoss(ignore_index=0)``
directly in the training loop. This module provides the masked cross-entropy
loss used in the YOLO+LSTM model (where masking is applied manually) and
the WarmupScheduler used in the Transformer training loops.
"""

import torch
import torch.nn as nn


def masked_cross_entropy_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    padding_idx: int = 0
) -> torch.Tensor:
    """Compute masked cross-entropy loss, ignoring padding positions.

    Used in the YOLO+LSTM model (``YOLOCaptioningModelLSTM.calculate_loss``).
    Unlike ``nn.CrossEntropyLoss(ignore_index=0)``, this loss normalizes by
    the number of non-padding tokens rather than by batch * seq_len.

    Args:
        y_pred: Logits tensor ``(batch, seq_len, vocab_size)``.
        y_true: Target token indices ``(batch, seq_len)``.
        padding_idx: Index of the padding token (default: 0).

    Returns:
        Scalar loss tensor (mean over non-padding positions).
    """
    criterion = nn.CrossEntropyLoss(reduction='none')
    mask = (y_true != padding_idx).float()
    loss_ = criterion(y_pred.reshape(-1, y_pred.size(-1)), y_true.reshape(-1))
    loss_ = loss_.view(y_true.size())
    loss_ *= mask
    return torch.sum(loss_) / torch.sum(mask)


def standard_cross_entropy_loss(padding_idx: int = 0) -> nn.CrossEntropyLoss:
    """Return a standard CrossEntropyLoss that ignores padding positions.

    Used in ResNet+LSTM, ResNet+Transformer, EfficientNet+LSTM,
    EfficientNet+Transformer, and YOLO+Transformer training loops.

    Args:
        padding_idx: Index of the padding token (default: 0).

    Returns:
        nn.CrossEntropyLoss instance with ``ignore_index=padding_idx``.
    """
    return nn.CrossEntropyLoss(ignore_index=padding_idx)
