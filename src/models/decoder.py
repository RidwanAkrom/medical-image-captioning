"""
src/models/decoder.py
======================
Language decoder implementations for the Medical Image Captioning project.

Supported decoders:
    - ``LSTMDecoder``               — autoregressive LSTM decoder
    - ``PositionalEmbedding``       — learned token + position embeddings
    - ``TransformerDecoderBlock``   — causal Transformer decoder (ResNet/EfficientNet)
    - ``YOLOTransformerDecoderBlock`` — Transformer decoder for YOLO models
"""

import math

import torch
import torch.nn as nn

from configs.config import EMBED_DIM, FF_DIM, NUM_HEADS_DECODER, NUM_HEADS_YOLO, VOCAB_SIZE, SEQ_LENGTH


# =============================================================================
# 1. LSTM Decoder
# =============================================================================

class LSTMDecoder(nn.Module):
    """Autoregressive LSTM-based caption decoder.

    Takes a sequence of token indices and the initial hidden/cell states from
    the CNN-LSTM encoder, and produces logits over the vocabulary at each
    position.

    Architecture:
        Embedding(vocab_size, embed_dim)
        → LSTM(embed_dim, embed_dim, batch_first=True)
        → Linear(embed_dim, vocab_size)

    Args:
        vocab_size: Total vocabulary size.
        embed_dim: Token embedding and LSTM hidden state dimension.

    Input:
        inputs: ``(batch, seq_len)`` — token indices
        h:      ``(batch, embed_dim)`` — initial hidden state from encoder
        c:      ``(batch, embed_dim)`` — initial cell state from encoder

    Output:
        logits: ``(batch, seq_len, vocab_size)``
        h_out:  ``(batch, embed_dim)``
        c_out:  ``(batch, embed_dim)``
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=embed_dim,
            num_layers=1,
            batch_first=True
        )
        # Output logits — softmax handled by CrossEntropyLoss during training
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, inputs: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        """
        Args:
            inputs: Token indices ``(batch, seq_len)``.
            h: Initial hidden state ``(batch, embed_dim)``.
            c: Initial cell state ``(batch, embed_dim)``.

        Returns:
            Tuple ``(logits, h_out, c_out)``.
        """
        x = self.embedding(inputs)          # (batch, seq_len, embed_dim)
        # LSTM expects h, c with shape (num_layers, batch, hidden)
        h = h.unsqueeze(0)
        c = c.unsqueeze(0)
        x, (h_out, c_out) = self.lstm(x, (h, c))  # x: (batch, seq_len, embed_dim)
        logits = self.fc(x)                         # (batch, seq_len, vocab_size)
        return logits, h_out.squeeze(0), c_out.squeeze(0)


# =============================================================================
# 2. Positional Embedding  (Transformer decoders)
# =============================================================================

class PositionalEmbedding(nn.Module):
    """Learned token + position embeddings for the Transformer decoder.

    Combines a learned token embedding (scaled by √embed_dim) with a learned
    positional embedding.

    Args:
        sequence_length: Maximum sequence length.
        vocab_size: Total vocabulary size.
        embed_dim: Embedding dimension.

    Input:  ``(batch, seq_len)`` token indices
    Output: ``(batch, seq_len, embed_dim)``
    """

    def __init__(
        self,
        sequence_length: int = SEQ_LENGTH,
        vocab_size: int = VOCAB_SIZE,
        embed_dim: int = EMBED_DIM
    ):
        super().__init__()
        self.token_embeddings = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )
        self.position_embeddings = nn.Embedding(
            num_embeddings=sequence_length,
            embedding_dim=embed_dim
        )
        self.embed_scale = math.sqrt(embed_dim)
        self.sequence_length = sequence_length

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Token indices ``(batch, seq_len)``.

        Returns:
            Embedded tensor ``(batch, seq_len, embed_dim)``.
        """
        seq_len = inputs.size(1)
        positions = torch.arange(0, seq_len, device=inputs.device)
        embedded_tokens = self.token_embeddings(inputs) * self.embed_scale
        embedded_positions = self.position_embeddings(positions)
        return embedded_tokens + embedded_positions.unsqueeze(0)


# =============================================================================
# 3. Transformer Decoder Block  (ResNet / EfficientNet + Transformer)
# =============================================================================

class TransformerDecoderBlock(nn.Module):
    """Transformer decoder for caption generation (ResNet / EfficientNet models).

    Architecture per decoding step:
        1. Positional embedding of input tokens
        2. Causal (masked) multi-head self-attention
        3. Cross-attention with the image encoder output
        4. Feed-forward network
        5. Linear projection to vocabulary logits

    Each sublayer uses a residual connection and LayerNorm.

    Args:
        embed_dim: Model embedding dimension.
        ff_dim: Feed-forward intermediate dimension.
        num_heads: Number of attention heads.
        vocab_size: Output vocabulary size.
        seq_length: Maximum sequence length.

    Input:
        inputs:           ``(batch, seq_len)`` token indices
        encoder_outputs:  ``(batch, enc_seq_len, embed_dim)`` from TransformerEncoderBlock
        key_padding_mask: ``(batch, seq_len)`` True where padding (optional)

    Output: logits ``(batch, seq_len, vocab_size)``
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        ff_dim: int = FF_DIM,
        num_heads: int = NUM_HEADS_DECODER,
        vocab_size: int = VOCAB_SIZE,
        seq_length: int = SEQ_LENGTH
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.ff_dim = ff_dim
        self.num_heads = num_heads

        self.embedding = PositionalEmbedding(
            sequence_length=seq_length,
            vocab_size=vocab_size,
            embed_dim=embed_dim
        )

        # Masked self-attention (causal)
        self.attention_1 = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads,
            dropout=0.1, batch_first=True
        )
        # Cross-attention with image encoder output
        self.attention_2 = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads,
            dropout=0.1, batch_first=True
        )

        self.layernorm_1 = nn.LayerNorm(embed_dim)
        self.layernorm_2 = nn.LayerNorm(embed_dim)
        self.layernorm_3 = nn.LayerNorm(embed_dim)

        self.ffn_layer_1 = nn.Linear(embed_dim, ff_dim)
        self.ffn_relu = nn.ReLU()
        self.ffn_layer_2 = nn.Linear(ff_dim, embed_dim)

        self.dropout_1 = nn.Dropout(0.3)
        self.dropout_2 = nn.Dropout(0.5)

        # Output projection to vocabulary
        self.out = nn.Linear(embed_dim, vocab_size)

    def get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate an upper-triangular causal attention mask.

        Positions set to True are masked (not attended to).

        Args:
            seq_len: Sequence length.
            device: Target device.

        Returns:
            Boolean mask of shape ``(seq_len, seq_len)``.
        """
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device), diagonal=1
        ).bool()
        return mask

    def forward(
        self,
        inputs: torch.Tensor,
        encoder_outputs: torch.Tensor,
        key_padding_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            inputs: Token indices ``(batch, seq_len)``.
            encoder_outputs: Image features ``(batch, enc_seq_len, embed_dim)``.
            key_padding_mask: Padding mask ``(batch, seq_len)``. True = masked.

        Returns:
            Logits tensor ``(batch, seq_len, vocab_size)``.
        """
        x = self.embedding(inputs)  # (batch, seq_len, embed_dim)
        seq_len = x.size(1)

        causal_mask = self.get_causal_mask(seq_len, x.device)

        # 1. Masked self-attention
        attn_out_1, _ = self.attention_1(
            query=x, key=x, value=x,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask
        )
        out_1 = self.layernorm_1(x + attn_out_1)

        # 2. Cross-attention with encoder
        attn_out_2, _ = self.attention_2(
            query=out_1, key=encoder_outputs, value=encoder_outputs
        )
        out_2 = self.layernorm_2(out_1 + attn_out_2)

        # 3. Feed-forward network
        ffn_out = self.ffn_relu(self.ffn_layer_1(out_2))
        ffn_out = self.dropout_1(ffn_out)
        ffn_out = self.ffn_layer_2(ffn_out)
        ffn_out = self.layernorm_3(ffn_out + out_2)
        ffn_out = self.dropout_2(ffn_out)

        # 4. Output logits
        preds = self.out(ffn_out)  # (batch, seq_len, vocab_size)
        return preds


# =============================================================================
# 4. YOLO Transformer Decoder Block  (YOLO + Transformer architecture)
# =============================================================================

class YOLOTransformerDecoderBlock(nn.Module):
    """Transformer decoder for caption generation (YOLO+Transformer model).

    Architecture:
        1. Positional embedding
        2. Causal self-attention + residual + LayerNorm
        3. Cross-attention with encoder + residual + LayerNorm
        4. Feed-forward network + residual + LayerNorm
        5. Linear output projection

    Differs from ``TransformerDecoderBlock`` in that the causal mask uses
    ``float('-inf')`` rather than a boolean mask, and the overall structure
    follows the YOLO+Transformer notebook implementation.

    Args:
        embed_dim: Model embedding dimension.
        dense_dim: Feed-forward intermediate dimension.
        num_heads: Number of attention heads.
        vocab_size: Output vocabulary size.
        max_seq_len: Maximum sequence length.
        dropout: Dropout probability for attention and FFN.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        dense_dim: int = FF_DIM,
        num_heads: int = NUM_HEADS_YOLO,
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = SEQ_LENGTH,
        dropout: float = 0.3
    ):
        super().__init__()
        self.embedding = PositionalEmbedding(max_seq_len, vocab_size, embed_dim)
        self.attn1 = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn2 = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dense_dim),
            nn.ReLU(),
            nn.Linear(dense_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def generate_causal_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """Generate a float causal attention mask (upper-triangular, -inf).

        Args:
            sz: Sequence length.
            device: Target device.

        Returns:
            Float mask of shape ``(sz, sz)``.
        """
        return torch.triu(
            torch.ones(sz, sz, device=device) * float('-inf'), diagonal=1
        )

    def forward(
        self,
        captions: torch.Tensor,
        encoder_out: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            captions: Token indices ``(batch, seq_len)``.
            encoder_out: Encoded image features ``(batch, enc_seq_len, embed_dim)``.

        Returns:
            Logits tensor ``(batch, seq_len, vocab_size)``.
        """
        seq_len = captions.size(1)
        x = self.embedding(captions)
        x = self.dropout(x)
        causal_mask = self.generate_causal_mask(seq_len, x.device)
        padding_mask = (captions == 0)

        attn1_out, _ = self.attn1(x, x, x, attn_mask=causal_mask, key_padding_mask=padding_mask)
        x = self.norm1(x + attn1_out)

        attn2_out, _ = self.attn2(x, encoder_out, encoder_out)
        x = self.norm2(x + attn2_out)

        ffn_out = self.ffn(x)
        x = self.norm3(x + ffn_out)
        return self.fc_out(x)
