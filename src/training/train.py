"""
src/training/train.py
======================
Training utilities for the Medical Image Captioning project.

Includes:
    - calculate_accuracy  — masked token-level accuracy
    - WarmupScheduler     — linear warmup learning rate scheduler
    - EarlyStopping       — patience-based early stopping with weight restore
    - train_epoch         — single training epoch loop
    - train_model         — full multi-epoch training loop
"""

import os
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from configs.config import VOCAB_SIZE


# =============================================================================
# ACCURACY UTILITY
# =============================================================================

def calculate_accuracy(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    pad_idx: int = 0
) -> torch.Tensor:
    """Calculate token-level accuracy, excluding padding positions.

    Args:
        y_true: Target token indices ``(batch, seq_len)``.
        y_pred: Logits ``(batch, seq_len, vocab_size)``.
        pad_idx: Index of the padding token to ignore.

    Returns:
        Scalar accuracy tensor.
    """
    predicted = y_pred.argmax(dim=-1)       # (batch, seq_len)
    mask = (y_true != pad_idx)
    correct = (predicted == y_true) & mask
    accuracy = correct.sum().float() / mask.sum().float()
    return accuracy


# =============================================================================
# LEARNING RATE SCHEDULER
# =============================================================================

class WarmupScheduler:
    """Linear warmup learning rate scheduler.

    Linearly increases the learning rate from 0 to ``post_warmup_lr``
    over ``warmup_steps`` steps. After warmup, the rate is held constant.

    Used in the ResNet+Transformer training loop.

    Args:
        optimizer: PyTorch optimizer to schedule.
        warmup_steps: Number of steps for linear warmup.
        post_warmup_lr: Target learning rate after warmup completes.

    Example::

        num_train_steps = len(train_loader) * EPOCHS
        num_warmup_steps = num_train_steps // 15
        scheduler = WarmupScheduler(optimizer, num_warmup_steps, lr=1e-5)

        for step in training_loop:
            current_lr = scheduler.step()
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_steps: int,
        post_warmup_lr: float
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.post_warmup_lr = post_warmup_lr
        self.current_step = 0

    def step(self) -> float:
        """Advance one step and update the optimizer's learning rate.

        Returns:
            Current learning rate.
        """
        self.current_step += 1
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr

    def get_lr(self) -> float:
        """Compute the current learning rate without advancing the step counter.

        Returns:
            Current learning rate.
        """
        if self.current_step <= self.warmup_steps:
            return self.post_warmup_lr * (self.current_step / self.warmup_steps)
        return self.post_warmup_lr


# =============================================================================
# EARLY STOPPING
# =============================================================================

class EarlyStopping:
    """Patience-based early stopping with best-weight restoration.

    Monitors the training loss each epoch. If no improvement is observed
    for ``patience`` consecutive epochs, sets ``should_stop = True``.
    The best model weights are saved internally and can be restored.

    Used in the ResNet+Transformer training loop.

    Args:
        patience: Number of epochs with no improvement before stopping.

    Example::

        early_stopping = EarlyStopping(patience=3)
        for epoch in range(EPOCHS):
            ...
            early_stopping.check(avg_loss, model)
            if early_stopping.should_stop:
                early_stopping.restore_best(model)
                break
    """

    def __init__(self, patience: int = 3):
        self.patience = patience
        self.counter = 0
        self.best_loss = None
        self.best_weights = None
        self.should_stop = False

    def check(self, val_loss: float, model: nn.Module) -> None:
        """Check whether training should stop based on the current loss.

        Args:
            val_loss: Current epoch loss (lower is better).
            model: The model being trained. Weights are saved on improvement.
        """
        if self.best_loss is None or val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

    def restore_best(self, model: nn.Module) -> None:
        """Restore the model to the best weights seen during training.

        Args:
            model: The model to restore weights to.
        """
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)
            print("Restored best model weights.")


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_epoch(
    model: nn.Module,
    loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    vocab_size: int = VOCAB_SIZE,
    lr_scheduler: WarmupScheduler = None,
    epoch: int = 0,
    num_epochs: int = 1,
) -> tuple:
    """Run a single training epoch.

    Args:
        model: The image captioning model to train.
        loader: DataLoader yielding ``(images, captions)`` batches.
        optimizer: PyTorch optimizer.
        criterion: Loss function (e.g. ``nn.CrossEntropyLoss(ignore_index=0)``).
        device: Training device.
        vocab_size: Vocabulary size (for reshaping logits).
        lr_scheduler: Optional WarmupScheduler. If provided, ``step()`` is
                      called after every batch.
        epoch: Current epoch number (0-indexed, used for progress bar).
        num_epochs: Total number of epochs (used for progress bar).

    Returns:
        Tuple ``(avg_loss, avg_accuracy)`` for the epoch.
    """
    model.train()
    # Keep the CNN backbone in eval mode to preserve frozen BatchNorm statistics
    if hasattr(model, 'cnn_model'):
        model.cnn_model.eval()
    elif hasattr(model, 'extractor_model'):
        model.extractor_model.eval()
    elif hasattr(model, 'extractor'):
        model.extractor.eval()

    epoch_loss = 0.0
    epoch_acc = 0.0
    num_batches = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
    for batch_img, batch_seq in pbar:
        batch_img = batch_img.to(device)
        batch_seq = batch_seq.to(device)

        # Teacher forcing: input = all tokens except last; target = all tokens except first
        seq_inp = batch_seq[:, :-1]   # (batch, SEQ_LENGTH - 1)
        seq_true = batch_seq[:, 1:]   # (batch, SEQ_LENGTH - 1)

        # Forward pass
        predictions = model(batch_img, seq_inp)  # (batch, SEQ_LENGTH-1, vocab_size)

        # Loss
        loss = criterion(
            predictions.reshape(-1, vocab_size),
            seq_true.reshape(-1)
        )

        # Accuracy
        acc = calculate_accuracy(seq_true, predictions)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping (used in YOLO+Transformer)
        if hasattr(optimizer, 'defaults') and optimizer.defaults.get('captioning_clip', False):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # Update learning rate (Transformer warmup scheduler)
        if lr_scheduler is not None:
            lr_scheduler.step()

        epoch_loss += loss.item()
        epoch_acc += acc.item()
        num_batches += 1

        pbar.set_postfix({
            'loss': f'{epoch_loss / num_batches:.4f}',
            'acc': f'{epoch_acc / num_batches:.4f}',
        })

    avg_loss = epoch_loss / num_batches
    avg_acc = epoch_acc / num_batches
    return avg_loss, avg_acc


def train_model(
    model: nn.Module,
    loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
    device: torch.device,
    vocab_size: int = VOCAB_SIZE,
    lr_scheduler: WarmupScheduler = None,
    early_stopping: EarlyStopping = None,
    save_path: str = None,
) -> dict:
    """Run the full training loop over multiple epochs.

    Args:
        model: The image captioning model.
        loader: Training DataLoader.
        optimizer: PyTorch optimizer.
        criterion: Loss function.
        epochs: Total number of training epochs.
        device: Training device.
        vocab_size: Vocabulary size.
        lr_scheduler: Optional WarmupScheduler (step called per batch).
        early_stopping: Optional EarlyStopping instance (checked per epoch).
        save_path: If provided, saves the model state dict to this path after
                   training completes.

    Returns:
        Dictionary ``{'loss': [...], 'acc': [...]}`` with per-epoch metrics.
    """
    history = {'loss': [], 'acc': []}

    for epoch in range(epochs):
        avg_loss, avg_acc = train_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            vocab_size=vocab_size,
            lr_scheduler=lr_scheduler,
            epoch=epoch,
            num_epochs=epochs,
        )

        history['loss'].append(avg_loss)
        history['acc'].append(avg_acc)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f} - acc: {avg_acc:.4f}")

        # Early stopping check
        if early_stopping is not None:
            early_stopping.check(avg_loss, model)
            if early_stopping.should_stop:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                early_stopping.restore_best(model)
                break

    # Save model weights
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to: {save_path}")

    return history
