"""
src/evaluation/inference.py
============================
Inference / caption generation utilities for the Medical Image Captioning project.

Provides autoregressive caption generation for both LSTM and Transformer decoder
architectures, plus model loading helpers.

Functions:
    generate_caption_lstm          — greedy LSTM caption generation
    generate_caption_transformer   — greedy Transformer caption generation
    load_model                     — load a trained model from a checkpoint
"""

import time

import torch
from PIL import Image

from configs.config import SEQ_LENGTH, IMAGE_SIZE


# =============================================================================
# LSTM CAPTION GENERATION
# =============================================================================

def generate_caption_lstm(
    image_path: str,
    model,
    vocab,
    transform,
    device: torch.device,
    max_len: int = SEQ_LENGTH,
) -> tuple:
    """Generate a caption from a single image using an LSTM-based model.

    Uses greedy (argmax) autoregressive decoding, starting from the <start>
    token and stopping at <end> or when max_len is reached.

    Works with:
        - ResNet101 + LSTM  (ImageCaptioningModelLSTM, cnn_feature_dim=2048)
        - EfficientNetV2-M + LSTM  (ImageCaptioningModelLSTM, cnn_feature_dim=1280)
        - YOLO + LSTM  (YOLOCaptioningModelLSTM)

    Args:
        image_path: Path to the input image file.
        model: Trained image captioning model in eval mode.
        vocab: Vocabulary instance with ``word2idx`` and ``decode_idx``.
        transform: Image preprocessing transform (torchvision.transforms.Compose).
        device: Inference device.
        max_len: Maximum caption length (number of tokens).

    Returns:
        Tuple ``(caption_string, inference_time_seconds)``.
        ``caption_string`` does not include <start> or <end> tokens.
    """
    model.eval()

    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)  # (1, 3, H, W)

    # Synchronize GPU before timing
    if device.type == 'cuda':
        torch.cuda.synchronize()
    start_time = time.time()

    with torch.no_grad():
        # Determine model type and extract features
        if hasattr(model, 'cnn_model'):
            # ResNet or EfficientNet + LSTM
            model.cnn_model.eval()
            img_features = model.cnn_model(img_tensor)
            b, c = img_features.size(0), model.cnn_feature_dim
            img_features = img_features.view(b, c, -1).permute(0, 2, 1)
            h, c_state = model.encoder(img_features)

            start_idx = vocab.word2idx.get('<start>', vocab.word2idx.get('start', 0))
            current_token = torch.tensor([[start_idx]], dtype=torch.long, device=device)
            decoded_caption = []

            for _ in range(max_len - 1):
                logits, h, c_state = model.decoder(current_token, h, c_state)
                predicted_idx = logits.argmax(dim=-1).item()
                predicted_word = vocab.decode_idx(predicted_idx)

                if predicted_word in ('<end>', 'end', ''):
                    break
                decoded_caption.append(predicted_word)
                current_token = torch.tensor([[predicted_idx]], dtype=torch.long, device=device)

        elif hasattr(model, 'extractor_model'):
            # YOLO + LSTM
            img_features = model.extractor_model(img_tensor)
            h, c_state = model.encoder(img_features)

            start_idx = vocab.word2idx.get('<start>', 1)
            end_idx = vocab.word2idx.get('<end>', 2)
            current_token = torch.tensor([[start_idx]], dtype=torch.long, device=device)
            decoded_caption = []

            for _ in range(max_len):
                x = model.decoder.embedding(current_token)
                x, (h, c_state) = model.decoder.lstm(x, (h, c_state))
                preds = model.decoder.fc(x)
                pred_idx = torch.argmax(preds, dim=-1).item()

                if pred_idx == end_idx:
                    break
                word = vocab.decode_idx(pred_idx)
                decoded_caption.append(word)
                current_token = torch.tensor([[pred_idx]], dtype=torch.long, device=device)
        else:
            raise ValueError("Unsupported model architecture for LSTM inference.")

    if device.type == 'cuda':
        torch.cuda.synchronize()
    inference_time = time.time() - start_time

    return ' '.join(decoded_caption), inference_time


# =============================================================================
# TRANSFORMER CAPTION GENERATION
# =============================================================================

def generate_caption_transformer(
    image_path: str,
    model,
    vocab,
    transform,
    device: torch.device,
    max_len: int = SEQ_LENGTH,
) -> str:
    """Generate a caption from a single image using a Transformer-based model.

    Uses greedy autoregressive decoding. At each step, the full generated
    sequence is fed into the decoder and the next token is selected from
    the last position.

    Works with:
        - ResNet101 + Transformer  (ImageCaptioningModelTransformer)
        - EfficientNetV2-M + Transformer  (ImageCaptioningModelTransformer)
        - YOLO + Transformer  (YOLOCaptioningModelTransformer)

    Args:
        image_path: Path to the input image file.
        model: Trained image captioning model in eval mode.
        vocab: Vocabulary instance with ``word2idx``, ``encode``, and ``idx2word``.
        transform: Image preprocessing transform.
        device: Inference device.
        max_len: Maximum caption length (number of tokens).

    Returns:
        Generated caption string (without <start>/<end> tokens).
    """
    model.eval()

    image = Image.open(image_path).convert('RGB')
    image = transform(image).unsqueeze(0).to(device)  # (1, 3, H, W)

    with torch.no_grad():
        # Extract and encode image features
        if hasattr(model, 'cnn_model'):
            # ResNet or EfficientNet + Transformer
            model.cnn_model.eval()
            img_features = model.cnn_model(image)
            b, c = img_features.size(0), model.cnn_feature_dim
            img_features = img_features.view(b, c, -1).permute(0, 2, 1)
            encoded_img = model.encoder(img_features)
        elif hasattr(model, 'extractor'):
            # YOLO + Transformer
            img_feats = model.extractor(image)
            img_feats = model.relu(model.feature_projection(img_feats))
            encoded_img = model.encoder(img_feats)
        else:
            raise ValueError("Unsupported model architecture for Transformer inference.")

        # Autoregressive generation
        start_token = vocab.word2idx.get('<start>', 1)
        end_token = vocab.word2idx.get('<end>', 2)
        index_lookup = vocab.idx2word

        decoded_caption = '<start>'

        for i in range(max_len - 1):
            tokenized = vocab.encode(decoded_caption, max_len - 1)
            tokenized = torch.tensor([tokenized], dtype=torch.long, device=device)

            if hasattr(model, 'cnn_model'):
                # ResNet/EfficientNet Transformer decoder needs padding mask
                key_padding_mask = (tokenized == 0)
                predictions = model.decoder(tokenized, encoded_img, key_padding_mask)
            else:
                # YOLO Transformer decoder handles padding internally
                predictions = model.decoder(tokenized, encoded_img)

            sampled_token_index = predictions[0, i, :].argmax().item()
            sampled_token = index_lookup.get(sampled_token_index, '[UNK]')

            if sampled_token == '<end>':
                break
            decoded_caption += ' ' + sampled_token

    return decoded_caption.replace('<start> ', '').replace('<start>', '').strip()


# =============================================================================
# MODEL LOADING HELPER
# =============================================================================

def load_model(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
    strict: bool = True,
) -> torch.nn.Module:
    """Load trained weights into a model from a checkpoint file.

    Args:
        model: Pre-built model instance with the same architecture as the checkpoint.
        checkpoint_path: Path to the ``.pt`` or ``.pth`` checkpoint file.
        device: Device to load the model onto.
        strict: If True, requires exact key match between checkpoint and model.

    Returns:
        Model with loaded weights, moved to ``device`` and set to eval mode.

    Example::

        model = ImageCaptioningModelLSTM(cnn_model, encoder, decoder)
        model = load_model(model, "checkpoints/resnet_lstm.pt", device)
    """
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=strict)
    model = model.to(device)
    model.eval()
    print(f"Model loaded from: {checkpoint_path}")
    return model
