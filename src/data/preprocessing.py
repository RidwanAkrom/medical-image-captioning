"""
src/data/preprocessing.py
==========================
Image and text preprocessing utilities for the Medical Image Captioning project.

Includes:
- Text cleaning and normalization
- Vocabulary class (word ↔ index mapping)
- Image transforms for training and inference
- Utility for loading images for display
"""

import re
from collections import Counter

import numpy as np
from PIL import Image

import torchvision.transforms as transforms

from configs.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, VOCAB_SIZE


# =============================================================================
# TEXT PREPROCESSING
# =============================================================================

def preprocess_text(caption: str) -> str:
    """Clean and standardize a caption string.

    Steps:
        1. Convert to lowercase.
        2. Remove all characters except lowercase letters and spaces.
        3. Normalize multiple consecutive spaces to a single space.

    Args:
        caption: Raw caption string.

    Returns:
        Cleaned caption string.
    """
    caption = str(caption).lower()
    caption = re.sub(r'[^a-z ]', '', caption)
    caption = re.sub(r'\s+', ' ', caption)
    return caption.strip()


# =============================================================================
# VOCABULARY CLASS
# =============================================================================

class Vocabulary:
    """Custom vocabulary class for caption tokenization.

    Provides word-to-index and index-to-word mappings.

    Special tokens:
        - Index 0: '' (padding token)
        - Index 1: '[UNK]' (unknown token)

    Args:
        max_tokens: Maximum vocabulary size (including padding and unknown).

    Example::

        vocab = Vocabulary(max_tokens=200)
        vocab.build_vocab(list_of_caption_strings)
        indices = vocab.encode("colposcopic examination reveals", max_length=27)
        word = vocab.decode_idx(5)
    """

    def __init__(self, max_tokens: int = VOCAB_SIZE):
        self.word2idx: dict = {}
        self.idx2word: dict = {}
        self.max_tokens = max_tokens
        self.word_counts: Counter = Counter()

    def build_vocab(self, captions: list) -> None:
        """Build the vocabulary from a list of caption strings.

        Counts word frequencies across all captions and selects the top
        (max_tokens - 2) most frequent words.

        Args:
            captions: List of caption strings (already preprocessed and
                      including <start> / <end> tokens).
        """
        for caption in captions:
            for word in caption.split():
                self.word_counts[word] += 1

        # Index 0 = padding, Index 1 = unknown
        self.word2idx[''] = 0       # padding token
        self.idx2word[0] = ''
        self.word2idx['[UNK]'] = 1  # unknown token
        self.idx2word[1] = '[UNK]'

        # Sort by frequency, take top (max_tokens - 2) words
        sorted_words = self.word_counts.most_common(self.max_tokens - 2)
        for offset, (word, _) in enumerate(sorted_words):
            idx = offset + 2
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        print(f"Vocabulary built with {len(self.word2idx)} tokens")

    def encode(self, text: str, max_length: int) -> list:
        """Convert a text string to a padded list of token indices.

        Args:
            text: Caption string to tokenize.
            max_length: Fixed output length. Sequences are truncated or
                        padded with index 0 to reach this length.

        Returns:
            List of integer token indices of length max_length.
        """
        tokens = [self.word2idx.get(word, 1) for word in text.split()]
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
        while len(tokens) < max_length:
            tokens.append(0)  # padding
        return tokens

    def decode_idx(self, idx: int) -> str:
        """Return the word for a single index.

        Args:
            idx: Token index.

        Returns:
            Corresponding word string, or '[UNK]' if not found.
        """
        return self.idx2word.get(idx, '[UNK]')

    def save(self, path: str) -> None:
        """Save vocabulary mappings to a JSON file.

        Args:
            path: File path to save the vocabulary JSON.
        """
        import json
        data = {
            "config": {
                "vocab_size": len(self.word2idx),
                "max_tokens": self.max_tokens
            },
            "index_to_word": {str(k): v for k, v in self.idx2word.items()},
            "word_to_index": self.word2idx
        }
        with open(path, 'w') as f:
            json.dump(data, f)
        print(f"Vocabulary saved to: {path}")

    def load(self, path: str) -> None:
        """Load vocabulary mappings from a JSON file.

        Args:
            path: File path to the saved vocabulary JSON.
        """
        import json
        with open(path, 'r') as f:
            data = json.load(f)
        self.word2idx = data['word_to_index']
        self.idx2word = {int(k): v for k, v in data['index_to_word'].items()}
        self.max_tokens = data['config']['max_tokens']
        print(f"Vocabulary loaded from: {path} ({len(self.word2idx)} tokens)")

    def __len__(self) -> int:
        return len(self.word2idx)


# =============================================================================
# IMAGE TRANSFORMS
# =============================================================================

def get_train_transform(image_size: tuple = IMAGE_SIZE) -> transforms.Compose:
    """Return the image transform pipeline used during training.

    Applies resize, ToTensor conversion, and ImageNet normalization.
    Required for pretrained ResNet and EfficientNet encoders.

    Args:
        image_size: Target (H, W) tuple. Default: (224, 224).

    Returns:
        torchvision.transforms.Compose pipeline.
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),          # Converts PIL image to [0,1] float tensor (C,H,W)
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


def get_yolo_transform(image_size: tuple = IMAGE_SIZE) -> transforms.Compose:
    """Return the image transform pipeline used for YOLO-based models.

    YOLO backbone does not require ImageNet normalization.

    Args:
        image_size: Target (H, W) tuple. Default: (224, 224).

    Returns:
        torchvision.transforms.Compose pipeline.
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),  # Converts to [0,1] float tensor (C,H,W)
    ])


def get_test_transform(image_size: tuple = IMAGE_SIZE) -> transforms.Compose:
    """Return the image transform pipeline used during evaluation and inference.

    Identical to the training transform (resize + normalize).

    Args:
        image_size: Target (H, W) tuple. Default: (224, 224).

    Returns:
        torchvision.transforms.Compose pipeline.
    """
    return get_train_transform(image_size)


# =============================================================================
# DISPLAY UTILITY
# =============================================================================

def decode_and_resize(image_path: str, image_size: tuple = IMAGE_SIZE) -> np.ndarray:
    """Load an image and resize it for display (no normalization).

    Args:
        image_path: Path to the image file.
        image_size: Target (W, H) tuple for PIL resize. Default: (224, 224).

    Returns:
        NumPy array of shape (H, W, 3) suitable for matplotlib.imshow().
    """
    img = Image.open(image_path).convert('RGB')
    img = img.resize(image_size)
    return np.array(img)


# =============================================================================
# CAPTION PAIR BUILDER
# =============================================================================

def build_image_caption_pairs(
    df,
    images_dir: str,
    image_col: str = "image",
    caption_col: str = "caption"
) -> tuple:
    """Build lists of captions and (image_path, caption) pairs from a DataFrame.

    Args:
        df: pandas DataFrame with columns for image filenames and captions.
        images_dir: Directory containing the image files.
        image_col: Column name for image filenames.
        caption_col: Column name for caption text.

    Returns:
        Tuple of (all_captions, image_caption_pairs) where:
            - all_captions: list of cleaned caption strings (with <start>/<end>)
            - image_caption_pairs: list of (full_image_path, caption) tuples
    """
    import os
    import pandas as pd

    all_captions = []
    image_caption_pairs = []

    for _, row in df.iterrows():
        img_name = row[image_col]
        caption = row[caption_col]
        if pd.notna(caption):
            cleaned = preprocess_text(caption)
            full_caption = f"<start> {cleaned} <end>"
            all_captions.append(full_caption)
            img_path = os.path.join(images_dir, img_name)
            image_caption_pairs.append((img_path, full_caption))

    return all_captions, image_caption_pairs
