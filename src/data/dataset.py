"""
src/data/dataset.py
====================
PyTorch Dataset and DataLoader utilities for the Medical Image Captioning project.

Classes:
    ImageCaptionDataset — loads image-caption pairs and tokenizes captions.

Functions:
    create_dataloader    — convenience wrapper around DataLoader creation.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from configs.config import SEQ_LENGTH


class ImageCaptionDataset(Dataset):
    """PyTorch Dataset for image-caption pairs.

    Loads images from disk, applies optional transforms, and converts captions
    to fixed-length token index sequences.

    Args:
        image_caption_pairs: List of ``(image_path, caption_string)`` tuples.
            Captions should already be preprocessed and include <start>/<end>.
        vocab: Vocabulary instance with an ``encode(text, max_length)`` method.
        seq_length: Fixed token sequence length. Captions are truncated or
                    padded to this length.
        transform: Optional torchvision transform applied to each image.
                   If None, the raw PIL image is returned.

    Example::

        dataset = ImageCaptionDataset(
            image_caption_pairs=pairs,
            vocab=vocab,
            seq_length=27,
            transform=get_train_transform()
        )
        image_tensor, token_tensor = dataset[0]
        # image_tensor: torch.Tensor (3, 224, 224)
        # token_tensor: torch.Tensor (27,) — dtype=torch.long
    """

    def __init__(
        self,
        image_caption_pairs: list,
        vocab,
        seq_length: int = SEQ_LENGTH,
        transform=None
    ):
        self.pairs = image_caption_pairs
        self.vocab = vocab
        self.seq_length = seq_length
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, caption = self.pairs[idx]

        # Load and transform image
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        # Tokenize caption to fixed length
        tokens = self.vocab.encode(caption, self.seq_length)
        tokens = torch.tensor(tokens, dtype=torch.long)

        return image, tokens


def create_dataloader(
    dataset: ImageCaptionDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """Create a DataLoader for an ImageCaptionDataset.

    Args:
        dataset: ImageCaptionDataset instance.
        batch_size: Number of samples per batch.
        shuffle: If True, shuffles the data at every epoch.
        num_workers: Number of subprocesses for data loading.
                     Set to 0 for compatibility on Windows.
        pin_memory: If True, copies tensors to CUDA pinned memory.
        drop_last: If True, drops the last incomplete batch.

    Returns:
        torch.utils.data.DataLoader instance.

    Example::

        loader = create_dataloader(train_dataset, batch_size=16, shuffle=True)
        for images, tokens in loader:
            ...
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )
