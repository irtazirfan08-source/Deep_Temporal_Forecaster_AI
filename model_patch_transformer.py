"""
Patch-based Time-Series Transformer Backbone (PatchTST-inspired)
Implements temporal patch tokenization, channel-independent self-attention,
multi-step forecasting, and reconstruction-based anomaly detection.
"""

import math
import torch
import torch.nn as nn
from typing import Tuple


class TemporalPatchEmbedding(nn.Module):
    """
    Slices a continuous 1D channel sequence into overlapping temporal patch tokens
    and projects them into a latent embedding dimension.
    """
    def __init__(self, patch_len: int = 16, stride: int = 8, d_model: int = 64):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.projection = nn.Linear(patch_len, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        # x shape: [Batch * Channels, Seq_Len]
        batch_channel, seq_len = x.shape
        num_patches = (seq_len - self.patch_len) // self.stride + 1

        # Unfold sequence into patches
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # patches shape: [Batch * Channels, Num_Patches, Patch_Len]

        embedded_patches = self.projection(patches)
        # embedded_patches shape: [Batch * Channels, Num_Patches, d_model]
        return embedded_patches, num_patches


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [Batch, Num_Patches, d_model]
        return x + self.pe[:, :x.size(1), :]


class PatchTemporalTransformer(nn.Module):
    def __init__(
        self,
        seq_len: int = 96,
        pred_len: int = 24,
        num_features: int = 3,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_features = num_features

        # Patch tokenization layer
        self.patch_embed = TemporalPatchEmbedding(patch_len=patch_len, stride=stride, d_model=d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model)

        # Transformer encoder backbone
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Calculate number of patches
        self.num_patches = (seq_len - patch_len) // stride + 1
        flatten_dim = self.num_patches * d_model

        # Dual Heads: Forecasting and Sequence Reconstruction (for Anomaly Scoring)
        self.forecasting_head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(flatten_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, pred_len)
        )

        self.reconstruction_head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(flatten_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, seq_len)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with Channel Independence.
        Args:
            x: Input tensor of shape [Batch, Seq_Len, Num_Features]
        Returns:
            forecast: [Batch, Pred_Len, Num_Features]
            reconstruction: [Batch, Seq_Len, Num_Features]
        """
        batch_size, seq_len, num_features = x.shape

        # Transpose and flatten for Channel Independence: [Batch * Num_Features, Seq_Len]
        x_reshaped = x.permute(0, 2, 1).reshape(batch_size * num_features, seq_len)

        # 1. Patch Tokenization
        patch_tokens, _ = self.patch_embed(x_reshaped)
        patch_tokens = self.pos_encoder(patch_tokens)

        # 2. Self-Attention Processing
        encoded_tokens = self.transformer_encoder(patch_tokens)

        # 3. Forecast Horizon Output
        forecast_flat = self.forecasting_head(encoded_tokens)
        forecast = forecast_flat.view(batch_size, num_features, self.pred_len).permute(0, 2, 1)

        # 4. Input Reconstruction Output
        recon_flat = self.reconstruction_head(encoded_tokens)
        reconstruction = recon_flat.view(batch_size, num_features, self.seq_len).permute(0, 2, 1)

        return forecast, reconstruction