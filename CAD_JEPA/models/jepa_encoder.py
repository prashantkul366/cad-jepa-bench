"""
CAD-JEPA Encoder — Stage 1
===========================
Operates natively on Text2CAD (T2C) flat token format.
No DeepCAD dependency.

Input (from Cad_VLM/dataprep/t2c_dataset.py):
    cad_vec   [B, L]  int32  — token indices 0-266
    flag_vec  [B, L]  int32  — token type; 11 = padding
    index_vec [B, L]  int32  — extrusion block index per token

Output:
    latent    [B, L, d_model]  float32

JEPA Objective (I-JEPA style):
    Context encoder  — processes input with masked positions → mask_token
    Target encoder   — EMA copy, processes full unmasked input
    Predictor        — lightweight transformer predicting target from context
    Loss             — smooth-L1 at masked non-padding positions
    Masking          — one random extrusion block per sample via index_vec
                       fallback: random span if only one block exists

NOTE: TransformerEncoderLayerImproved is sequence-first [L, B, d].
      We handle the [B, L, d] ↔ [L, B, d] transpose internally.
"""

import random
import torch
import torch.nn as nn

from CadSeqProc.utility.macro import MAX_CAD_SEQUENCE_LENGTH  # 272

from CAD_JEPA.models.layers.improved_transformer import TransformerEncoderLayerImproved
from CAD_JEPA.models.layers.transformer import TransformerEncoder
from rotary_embedding_torch import RotaryEmbedding

# ── T2C token constants ────────────────────────────────────────────────────────
T2C_VOCAB_SIZE = 267   # token values span 0–266
T2C_PAD_IDX    = 0     # PADDING token value
T2C_FLAG_PAD   = 11    # flag_vec value marking padding positions


# ══════════════════════════════════════════════════════════════════════════════
# Masking
# ══════════════════════════════════════════════════════════════════════════════

def block_mask(
    index_vec: torch.Tensor,
    flag_vec:  torch.Tensor,
    mask_ratio_range: tuple = (0.15, 0.50),
) -> torch.Tensor:
    """
    Sample a boolean mask for JEPA pretraining.

    Strategy (per sample):
        1. Primary  — mask one randomly chosen extrusion block (index_vec).
        2. Fallback — if only one block exists, mask a random contiguous span.

    Args:
        index_vec        : [B, L] int  — block index per position
        flag_vec         : [B, L] int  — 11 marks padding positions
        mask_ratio_range : (min, max) fraction for fallback span masking

    Returns:
        mask : [B, L] bool — True = position is masked (to be predicted)
    """
    B, L   = index_vec.shape
    device = index_vec.device
    mask   = torch.zeros(B, L, dtype=torch.bool, device=device)

    for b in range(B):
        is_pad   = (flag_vec[b] == T2C_FLAG_PAD)
        is_valid = ~is_pad

        # Unique block indices with at least 2 valid tokens each
        valid_blocks = []
        for blk in index_vec[b][is_valid].unique().tolist():
            if ((index_vec[b] == blk) & is_valid).sum().item() > 1:
                valid_blocks.append(blk)

        if len(valid_blocks) > 1:
            # ── Primary: mask one random extrusion block ─────────────────────
            chosen = random.choice(valid_blocks)
            mask[b] = (index_vec[b] == chosen) & is_valid

        else:
            # ── Fallback: random contiguous span ─────────────────────────────
            valid_pos = torch.where(is_valid)[0]
            n_valid   = len(valid_pos)
            ratio     = random.uniform(*mask_ratio_range)
            n_mask    = max(1, int(n_valid * ratio))
            max_start = max(0, n_valid - n_mask)
            start     = random.randint(0, max_start)
            mask[b, valid_pos[start : start + n_mask]] = True

    return mask  # [B, L] bool


# ══════════════════════════════════════════════════════════════════════════════
# Encoder
# ══════════════════════════════════════════════════════════════════════════════

class CADJEPAEncoder(nn.Module):
    """
    Transformer encoder for T2C flat token sequences.

    Serves as both context encoder and EMA target encoder.
    Sequence-first convention is handled internally — external API is [B, L, d].

    Config attributes:
        d_model         int    512
        n_heads         int    8
        dim_feedforward int    2048
        n_layers        int    12
        dropout         float  0.1
    """

    def __init__(self, cfg):
        super().__init__()

        d     = cfg.d_model           # 512
        n_h   = cfg.n_heads           # 8
        ff    = cfg.dim_feedforward   # 2048
        n_lay = cfg.n_layers          # 12
        drop  = cfg.dropout           # 0.1

        # ── Token embedding ───────────────────────────────────────────────────
        self.token_embed = nn.Embedding(
            T2C_VOCAB_SIZE, d, padding_idx=T2C_PAD_IDX
        )
        nn.init.trunc_normal_(self.token_embed.weight, std=0.02)

        # ── Rotary positional embedding ───────────────────────────────────────
        # dim = d_head = d_model / n_heads
        # Shared across all layers — one RotaryEmbedding instance injected
        # into each MultiheadAttention.rotary_emb after layer creation.
        self.rotary = RotaryEmbedding(dim=d // n_h)

        # ── Transformer encoder ───────────────────────────────────────────────
        encoder_layer = TransformerEncoderLayerImproved(
            d_model=d,
            nhead=n_h,
            dim_feedforward=ff,
            dropout=drop,
        )
        self.transformer = TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=n_lay,
        )

        # Inject rotary embedding into every attention layer.
        # MultiheadAttention already has the RoPE path — just needs rotary_emb set.
        # TransformerEncoder.layers is a ModuleList of TransformerEncoderLayerImproved.
        for layer in self.transformer.layers:
            layer.self_attn.rotary_emb = self.rotary

        # ── Mask token ────────────────────────────────────────────────────────
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        # ── Output normalisation ──────────────────────────────────────────────
        self.output_norm = nn.LayerNorm(d)
    def forward(
        self,
        cad_vec:          torch.Tensor,
        mask:             torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            cad_vec          : [B, L]    int32  — T2C token indices 0-266
            mask             : [B, L]    bool   — True → replace with mask_token
                               Pass for context encoder; None for target encoder.
            key_padding_mask : [B, L]    bool   — True → ignore position
                               Computed as: flag_vec == T2C_FLAG_PAD

        Returns:
            latent           : [B, L, d] float32
        """
        # Embed tokens → [B, L, d]
        x = self.token_embed(cad_vec.long())

        # Context encoder: substitute masked positions with mask_token
        if mask is not None:
            x = torch.where(
                mask.unsqueeze(-1),           # [B, L, 1]
                self.mask_token.expand_as(x), # [B, L, d]
                x,
            )

        # TransformerEncoderLayerImproved is sequence-first → transpose
        x = x.transpose(0, 1)                             # [L, B, d]
        x = self.transformer(
            x,
            src_key_padding_mask=key_padding_mask,        # [B, L]
        )
        x = x.transpose(0, 1)                             # [B, L, d]

        x = self.output_norm(x)
        return x                                           # [B, L, d]

    @property
    def n_params(self) -> int:
        """Total parameter count (for logging)."""
        return sum(p.numel() for p in self.parameters())


# ══════════════════════════════════════════════════════════════════════════════
# Predictor
# ══════════════════════════════════════════════════════════════════════════════

class JEPAPredictor(nn.Module):
    """
    Narrow transformer mapping context latents → predicted target latents.

    Deliberately shallow (4 layers, d_model/2 width) so the encoder is
    forced to learn representations rather than the predictor memorising.
    Consistent with I-JEPA design principle.
    """

    def __init__(self, cfg):
        super().__init__()

        d_enc  = cfg.d_model        # 512
        d_pred = d_enc // 2         # 256
        n_h    = cfg.n_heads // 2   # 4
        ff     = d_pred * 4         # 1024
        drop   = cfg.dropout

        self.input_proj  = nn.Linear(d_enc, d_pred)
        self.output_proj = nn.Linear(d_pred, d_enc)

        encoder_layer = TransformerEncoderLayerImproved(
            d_model=d_pred,
            nhead=n_h,
            dim_feedforward=ff,
            dropout=drop,
        )
        self.transformer = TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=4,
        )
        # After creating self.transformer in JEPAPredictor.__init__:
        for layer in self.transformer.layers:
            layer.self_attn.rotary_emb = self.rotary
            
        self.norm = nn.LayerNorm(d_pred)

    def forward(
        self,
        context_latent:   torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            context_latent   : [B, L, d_enc]
            key_padding_mask : [B, L] bool

        Returns:
            pred_latent      : [B, L, d_enc]
            (loss computed at masked positions only, inside train_jepa.py)
        """
        x = self.input_proj(context_latent)         # [B, L, d_pred]
        x = x.transpose(0, 1)                       # [L, B, d_pred]
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        x = x.transpose(0, 1)                       # [B, L, d_pred]
        x = self.norm(x)
        x = self.output_proj(x)                     # [B, L, d_enc]
        return x