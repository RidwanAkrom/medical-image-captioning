"""
src/data/augmentation.py
=========================
Data augmentation pipeline for the Medical Image Captioning project.

The augmentation strategy balances the dataset by generating augmented images
until each caption class reaches a target sample count.

Augmentation transforms applied (via Albumentations):
    - Rotate(limit=15, p=1.0)       — random rotation up to ±15 degrees
    - HorizontalFlip(p=1.0)         — horizontal mirror flip
    - VerticalFlip(p=1.0)           — vertical mirror flip

These transforms are applied with probability 1.0 (always), producing a
distinct augmented variant per augmentation step.
"""

import os

import cv2
import numpy as np
import pandas as pd
import albumentations as A
from tqdm import tqdm

from configs.config import TARGET_PER_CAPTION


# =============================================================================
# AUGMENTATION PIPELINE
# =============================================================================

def get_augmentation_pipeline() -> A.Compose:
    """Return the Albumentations augmentation pipeline used in this project.

    Transforms (all applied with p=1.0):
        - Rotate: random rotation within ±15 degrees
        - HorizontalFlip: mirror along the vertical axis
        - VerticalFlip: mirror along the horizontal axis

    Returns:
        A.Compose pipeline.
    """
    return A.Compose([
        A.Rotate(limit=15, p=1.0),
        A.HorizontalFlip(p=1.0),
        A.VerticalFlip(p=1.0),
    ])


# =============================================================================
# AUGMENTATION RUNNER
# =============================================================================

def run_augmentation(
    df: pd.DataFrame,
    images_path: str,
    output_dir: str,
    output_excel_path: str,
    target_per_caption: int = TARGET_PER_CAPTION,
    image_col: str = "image",
    caption_col: str = "caption",
) -> pd.DataFrame:
    """Augment the training dataset to reach a target count per caption class.

    For each caption class:
        1. Copy the original images with a '_01' suffix (preserving originals).
        2. Generate augmented images until ``target_per_caption`` is reached.
           Augmented images are named with a zero-padded suffix (_02, _03, ...).

    Args:
        df: Training DataFrame with image filenames and captions.
        images_path: Directory containing the original training images.
        output_dir: Directory where augmented images will be saved.
        output_excel_path: Path to save the augmented dataset Excel file.
        target_per_caption: Target number of samples per caption class.
        image_col: Column name for image filenames in df.
        caption_col: Column name for captions in df.

    Returns:
        DataFrame of augmented image-caption pairs.
    """
    augment = get_augmentation_pipeline()
    os.makedirs(output_dir, exist_ok=True)

    augmented_rows = []
    caption_counts = df[caption_col].value_counts()

    for caption, count in tqdm(caption_counts.items(), desc="Augmenting"):
        rows = df[df[caption_col] == caption]
        images = rows[image_col].tolist()

        # ---------------------------------------------------------------
        # Step 1: Copy original images with '_01' suffix
        # ---------------------------------------------------------------
        for img_name in images:
            src = os.path.join(images_path, img_name)
            base_name = os.path.splitext(img_name)[0]
            new_img_name = f"{base_name}_01.jpg"
            dst = os.path.join(output_dir, new_img_name)

            if os.path.exists(src) and not os.path.exists(dst):
                img = cv2.imread(src)
                if img is not None:
                    cv2.imwrite(dst, img)
                    augmented_rows.append({"image": new_img_name, "caption": caption})
                else:
                    print(f"Warning: Could not read image {src}")
            elif os.path.exists(dst):
                augmented_rows.append({"image": new_img_name, "caption": caption})
            else:
                print(f"Warning: Original image {src} not found.")

        # ---------------------------------------------------------------
        # Step 2: Generate augmented copies if needed
        # ---------------------------------------------------------------
        n_aug = target_per_caption - count
        if n_aug <= 0:
            continue

        aug_per_img = int(np.ceil(n_aug / count))
        img_idx = 0

        for img_name in images:
            src = os.path.join(images_path, img_name)
            if not os.path.exists(src):
                print(f"Warning: Original image {src} not found for augmentation.")
                continue

            img = cv2.imread(src)
            if img is None:
                print(f"Warning: Could not read image {src} for augmentation.")
                continue

            base_name = os.path.splitext(img_name)[0]

            for i in range(aug_per_img):
                if img_idx >= n_aug:
                    break
                aug_img_name = f"{base_name}_{str(i + 2).zfill(2)}.jpg"
                try:
                    augmented = augment(image=img)['image']
                    cv2.imwrite(os.path.join(output_dir, aug_img_name), augmented)
                    augmented_rows.append({"image": aug_img_name, "caption": caption})
                    img_idx += 1
                except Exception as e:
                    print(f"Error augmenting image {src} iteration {i + 2}: {e}")

    augmented_df = pd.DataFrame(augmented_rows)
    augmented_df.to_excel(output_excel_path, index=False)
    print(f"Augmentation complete. Total augmented samples: {len(augmented_rows)}")
    print(f"Augmented dataset saved to: {output_excel_path}")

    return augmented_df
