"""Matched byte-level Transformer architectures for Soft-MTP vs H-Net Dynamic Chunking.

Implements:
  - `ntp`: Standard Next-Token Prediction (+ detached evaluation-only MTP probe heads)
  - `hard_mtp`: Hard Multi-Token Prediction (k=4)
  - `soft_mtp`: Soft Multi-Token Prediction with exact free KL self-distillation:
        h_ntp = h_ntp + (h_mtp.detach() - h_mtp)
  - `hnet_soft_mtp`: H-Net-style Dynamic Byte-Chunking Router + Soft-MTP
  - `hnet_ntp`: H-Net-style Dynamic Byte-Chunking Router + standard NTP (ablation)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 256
    d_model: int = 384
    n_heads: int = 6
    d_ff: int = 1536
    n_layers: int = 6
    max_seq_len: int = 256
    dropout: float = 0.0
    objective: str = "soft_mtp"  # ntp | hard_mtp | soft_mtp | hnet_soft_mtp | hnet_ntp
    mtp_k: int = 4
    lambda_mtp: float = 0.5
    hnet_target_n: float = 4.0
    lambda_ratio: float = 0.05


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def _precompute_rope(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    T = x.size(2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), cos, sin)
        k = _apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        if attn_mask is not None:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attn_mask=attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class DynamicChunkingRouter(nn.Module):
    """H-Net-style cosine-dissimilarity boundary router with STE and ratio loss."""

    def __init__(self, d_model: int, target_n: float = 4.0):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.target_n = target_n

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # h: [B, T, D]
        B, T, _ = h.shape
        q = F.normalize(self.q_proj(h).float(), dim=-1)
        k = F.normalize(self.k_proj(h).float(), dim=-1)

        # p_t = 0.5 * (1 - cos_sim(q_t, k_{t-1})), p_0 = 1.0
        cos_sim = (q[:, 1:] * k[:, :-1]).sum(dim=-1)
        p_rest = 0.5 * (1.0 - cos_sim)
        p_first = torch.ones((B, 1), device=h.device, dtype=p_rest.dtype)
        p = torch.cat([p_first, p_rest], dim=1).clamp(1e-4, 1.0 - 1e-4)

        b = (p >= 0.5).float()
        b[:, 0] = 1.0

        # H-Net Eq. 10 ratio loss encouraging boundary density F ≈ G ≈ 1 / N
        N = self.target_n
        F_rate = b.mean()
        G_rate = p.mean()
        ratio_loss = (N / (N - 1.0)) * ((N - 1.0) * F_rate * G_rate + (1.0 - F_rate) * (1.0 - G_rate))
        return p, b, ratio_loss


class ByteConceptTransformer(nn.Module):
    """Unified byte-level Transformer supporting NTP, Hard-MTP, Soft-MTP, and H-Net+Soft-MTP."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.is_hnet = cfg.objective in ("hnet_soft_mtp", "hnet_ntp")

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.head_dim = cfg.d_model // cfg.n_heads

        if self.is_hnet:
            # 2 byte-encoder layers + 3 chunk-main layers + 1 byte-decoder layer = 6 layers
            self.enc_layers = nn.ModuleList([
                TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(2)
            ])
            self.router = DynamicChunkingRouter(cfg.d_model, target_n=cfg.hnet_target_n)
            self.main_layers = nn.ModuleList([
                TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(3)
            ])
            self.chunk_norm = RMSNorm(cfg.d_model)
            self.dechunk_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.dec_layers = nn.ModuleList([
                TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(1)
            ])
        else:
            self.layers = nn.ModuleList([
                TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_layers)
            ])

        self.norm_ntp = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Shared-architecture MTP lookahead trunk (1 Transformer block + horizon heads)
        # For NTP models, this trunk is detached from backbone so NTP gradients are untouched.
        self.mtp_trunk = TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
        self.norm_mtp = RMSNorm(cfg.d_model)
        self.mtp_heads = nn.ModuleList([
            nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            for _ in range(max(0, cfg.mtp_k - 1))
        ])

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _run_hnet_backbone(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h_enc = x
        for layer in self.enc_layers:
            h_enc = layer(h_enc, cos, sin)

        p, b, ratio_loss = self.router(h_enc)

        # Pack selected boundary positions into batched chunk tensor [B, L_max, D]
        chunk_counts = b.sum(dim=1).long()
        L_max = int(chunk_counts.max().item())
        h_chunks = h_enc.new_zeros((B, L_max, D))
        valid_mask = torch.zeros((B, L_max), dtype=torch.bool, device=h_enc.device)

        for i in range(B):
            idx = torch.nonzero(b[i] > 0.5, as_tuple=False).squeeze(-1)
            L_i = idx.numel()
            h_chunks[i, :L_i] = h_enc[i, idx]
            valid_mask[i, :L_i] = True

        # Causal + valid-key attention mask for chunk backbone
        causal_c = torch.tril(torch.ones((L_max, L_max), dtype=torch.bool, device=h_enc.device))
        # [B, 1, L_max, L_max]: each query attends to valid causal keys (self always valid for valid queries)
        chunk_attn_mask = causal_c.unsqueeze(0).unsqueeze(0) & valid_mask.unsqueeze(1).unsqueeze(2)
        # Ensure padded query rows have at least diagonal True to avoid NaN softmax
        eye_c = torch.eye(L_max, dtype=torch.bool, device=h_enc.device).unsqueeze(0).unsqueeze(0)
        chunk_attn_mask = chunk_attn_mask | eye_c

        z = h_chunks
        for layer in self.main_layers:
            z = layer(z, cos[:L_max], sin[:L_max], attn_mask=chunk_attn_mask)
        z = self.chunk_norm(z)

        # Dechunking: causal upsampling back to byte positions with STE router confidence
        chunk_idx = (b.long().cumsum(dim=1) - 1).clamp(min=0, max=L_max - 1)  # [B, T]
        gather_idx = chunk_idx.unsqueeze(-1).expand(B, T, D)
        z_byte = torch.gather(z, dim=1, index=gather_idx)

        # Straight-through router confidence scaling so gradients flow into router p_t
        c = p * b + (1.0 - p) * (1.0 - b)
        ste_scale = (c / (c.detach() + 1e-6)).type_as(z_byte).unsqueeze(-1)
        h_dec = h_enc + self.dechunk_proj(z_byte * ste_scale)

        for layer in self.dec_layers:
            h_dec = layer(h_dec, cos, sin)

        return h_dec, p, b, ratio_loss

    def forward(
        self,
        input_ids: torch.Tensor,
        return_hidden: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass returning loss components, logits, hidden states, and router outputs."""
        B, T = input_ids.shape
        device = input_ids.device

        x = self.tok_emb(input_ids)
        cos, sin = _precompute_rope(T, self.head_dim, device)

        router_p: Optional[torch.Tensor] = None
        router_b: Optional[torch.Tensor] = None
        ratio_loss = x.new_zeros((), dtype=torch.float32)

        if self.is_hnet:
            h_base, router_p, router_b, ratio_loss = self._run_hnet_backbone(x, cos, sin)
        else:
            h_base = x
            for layer in self.layers:
                h_base = layer(h_base, cos, sin)

        h_ntp = self.norm_ntp(h_base)

        obj = self.cfg.objective
        if obj in ("ntp", "hnet_ntp"):
            # Detached evaluation-only MTP probe so NTP backbone gradients are 100% pure
            h_mtp = self.norm_mtp(self.mtp_trunk(h_base.detach(), cos, sin))
            h_ntp_eff = h_ntp
        elif obj == "hard_mtp":
            h_mtp = self.norm_mtp(self.mtp_trunk(h_base, cos, sin))
            h_ntp_eff = h_ntp
        elif obj in ("soft_mtp", "hnet_soft_mtp"):
            h_mtp = self.norm_mtp(self.mtp_trunk(h_base, cos, sin))
            # Exact one-line Soft-MTP free KL self-distillation gradient trick:
            # Forward: h_ntp_eff == h_ntp identically.
            # Backward: d(L_ntp + L_mtp_self)/d(h_mtp) == W^T (p_mtp - p_ntp) == grad KL(p_ntp || p_mtp).
            h_ntp_eff = h_ntp + (h_mtp.detach() - h_mtp)
        else:
            raise ValueError(f"Unknown objective: {obj}")

        logits_ntp = self.lm_head(h_ntp_eff)  # [B, T, V]
        logits_mtp_future = [head(h_mtp) for head in self.mtp_heads]  # list of [B, T, V] for t+2..t+k

        # Compute language modeling & lookahead losses
        # t+1 target: input_ids[:, 1:] predicted by logits_ntp[:, :-1]
        loss_ntp = F.cross_entropy(
            logits_ntp[:, :-1].reshape(-1, self.cfg.vocab_size),
            input_ids[:, 1:].reshape(-1),
        )

        # Multi-step future losses (t+2..t+k)
        future_losses = []
        for idx, logits_j in enumerate(logits_mtp_future):
            shift = idx + 2  # 2, 3, 4
            if T > shift:
                l_j = F.cross_entropy(
                    logits_j[:, :-shift].reshape(-1, self.cfg.vocab_size),
                    input_ids[:, shift:].reshape(-1),
                )
                future_losses.append(l_j)
        loss_mtp_future = sum(future_losses) / max(1, len(future_losses))

        if obj in ("soft_mtp", "hnet_soft_mtp"):
            logits_mtp_1 = self.lm_head(h_mtp)
            loss_mtp_self = F.cross_entropy(
                logits_mtp_1[:, :-1].reshape(-1, self.cfg.vocab_size),
                input_ids[:, 1:].reshape(-1),
            )
            total_loss = loss_ntp + loss_mtp_self + self.cfg.lambda_mtp * loss_mtp_future
        elif obj == "hard_mtp":
            loss_mtp_self = loss_ntp.new_zeros(())
            total_loss = loss_ntp + self.cfg.lambda_mtp * loss_mtp_future
        else:
            # ntp / hnet_ntp: probe loss only updates detached mtp_trunk & mtp_heads
            loss_mtp_self = loss_ntp.new_zeros(())
            total_loss = loss_ntp + self.cfg.lambda_mtp * loss_mtp_future

        if self.is_hnet:
            total_loss = total_loss + self.cfg.lambda_ratio * ratio_loss

        out: Dict[str, torch.Tensor] = {
            "loss": total_loss,
            "loss_ntp": loss_ntp,
            "loss_mtp_self": loss_mtp_self,
            "loss_mtp_future": loss_mtp_future,
            "loss_ratio": ratio_loss,
            "logits_ntp": logits_ntp,
            "logits_mtp_future": logits_mtp_future,
        }
        if return_hidden:
            out["h_base"] = h_base
            out["h_ntp"] = h_ntp
            out["h_mtp"] = h_mtp
        if router_p is not None:
            out["router_p"] = router_p
            out["router_b"] = router_b
        return out
