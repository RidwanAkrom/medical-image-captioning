"""
examples/example_inference.py
==============================
Example: Generate a caption from a single image using the best-performing model.

Best-performing model: ResNet101 + LSTM

Usage:
    python examples/example_inference.py --image examples/sample_image.jpg --checkpoint checkpoints/resnet_lstm.pt --vocab checkpoints/vocab.json

IMPORTANT:
    - You must provide your own authorized image.
    - The IARC dataset images are restricted and NOT included in this repository.
    - Do NOT use patient images without appropriate authorization.
    - This script is for demonstration and research purposes only.

Requirements:
    - Install dependencies: pip install -r requirements.txt
    - Download NLTK data: python -m nltk.downloader punkt wordnet
    - Place your trained model checkpoint in: checkpoints/resnet_lstm.pt
    - Place your saved vocabulary in: checkpoints/vocab.json
"""

import os
import sys
import argparse

# Allow imports from the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from configs.config import (
    EMBED_DIM,
    VOCAB_SIZE,
    SEQ_LENGTH,
    IMAGE_SIZE,
    RESNET101_FEATURE_DIM,
)
from src.data.preprocessing import Vocabulary, get_test_transform
from src.models.encoder import get_resnet101_cnn, CNNLSTMEncoder
from src.models.decoder import LSTMDecoder
from src.models.image_captioning import ImageCaptioningModelLSTM
from src.evaluation.inference import generate_caption_lstm, load_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Medical Image Captioning — ResNet101 + LSTM Inference Example"
    )
    parser.add_argument(
        '--image',
        type=str,
        default='examples/sample_image.jpg',
        help=(
            'Path to the input image. '
            'IMPORTANT: Use only authorized images. '
            'The IARC dataset is not included in this repository.'
        )
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='checkpoints/resnet_lstm.pt',
        help='Path to the trained ResNet+LSTM model checkpoint (.pt file).'
    )
    parser.add_argument(
        '--vocab',
        type=str,
        default='checkpoints/vocab.json',
        help='Path to the saved vocabulary JSON file.'
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # -------------------------------------------------------------------------
    # Device setup
    # -------------------------------------------------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # -------------------------------------------------------------------------
    # Input validation
    # -------------------------------------------------------------------------
    if not os.path.exists(args.image):
        print(
            f"\n[ERROR] Image not found: {args.image}\n"
            f"\nThis example requires you to provide an authorized colposcopy image.\n"
            f"The IARC dataset images are NOT included in this repository due to\n"
            f"data access and redistribution restrictions.\n\n"
            f"Please:\n"
            f"  1. Obtain authorized access to the IARC dataset (see data/README.md).\n"
            f"  2. Place your image at: {args.image}\n"
            f"  3. Re-run this script.\n"
        )
        sys.exit(1)

    if not os.path.exists(args.checkpoint):
        print(
            f"\n[ERROR] Checkpoint not found: {args.checkpoint}\n"
            f"Train the model using notebooks/03_model_training.ipynb first,\n"
            f"then save the weights to: {args.checkpoint}\n"
        )
        sys.exit(1)

    if not os.path.exists(args.vocab):
        print(
            f"\n[ERROR] Vocabulary file not found: {args.vocab}\n"
            f"The vocabulary is generated during training.\n"
            f"Run notebooks/02_preprocessing.ipynb and save vocab to: {args.vocab}\n"
        )
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Load vocabulary
    # -------------------------------------------------------------------------
    print("Loading vocabulary...")
    vocab = Vocabulary(max_tokens=VOCAB_SIZE)
    vocab.load(args.vocab)
    print(f"Vocabulary loaded: {len(vocab)} tokens")

    # -------------------------------------------------------------------------
    # Build model architecture
    # -------------------------------------------------------------------------
    print("Building model (ResNet101 + LSTM)...")
    cnn_model = get_resnet101_cnn()
    encoder = CNNLSTMEncoder(embed_dim=EMBED_DIM, cnn_feature_dim=RESNET101_FEATURE_DIM)
    decoder = LSTMDecoder(vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM)

    model = ImageCaptioningModelLSTM(
        cnn_model=cnn_model,
        encoder=encoder,
        decoder=decoder,
        cnn_feature_dim=RESNET101_FEATURE_DIM,
    )

    # -------------------------------------------------------------------------
    # Load trained weights
    # -------------------------------------------------------------------------
    model = load_model(model, args.checkpoint, device)

    # -------------------------------------------------------------------------
    # Image transform
    # -------------------------------------------------------------------------
    transform = get_test_transform(IMAGE_SIZE)

    # -------------------------------------------------------------------------
    # Generate caption
    # -------------------------------------------------------------------------
    print(f"\nGenerating caption for: {args.image}")
    print("-" * 50)

    caption, inference_time = generate_caption_lstm(
        image_path=args.image,
        model=model,
        vocab=vocab,
        transform=transform,
        device=device,
        max_len=SEQ_LENGTH,
    )

    print(f"Generated Caption: {caption}")
    print(f"Inference Time:    {inference_time:.4f} s ({inference_time * 1000:.2f} ms)")
    print("-" * 50)

    # -------------------------------------------------------------------------
    # Disclaimer
    # -------------------------------------------------------------------------
    print(
        "\nDISCLAIMER: This output is generated by a research model and is intended\n"
        "for educational and research purposes only. It is NOT a clinical diagnosis\n"
        "and must NOT be used as a substitute for professional medical evaluation.\n"
    )


if __name__ == '__main__':
    main()
