#!/usr/bin/env python3
# requires: torch>=2.0, numpy>=1.24
"""
v13_model.py — V13ExonRNN Architecture & Operational Policy (Phase 3).

Upgrades V12 DistanceMarginExonRNN:
  - 4D non-saturating evolutionary clock FiLM modulation:
      [d_K2P, d_relative, d_aa, d_aa_relative]
  - Supports Stage V13-A (25 exon dims, 6 macro dims) and
    Stage V13-B (26 exon dims, 12 macro dims with Human DIAMOND competitive margin).
  - Operational policy emits 4 calibrated tiers + AMBIGUOUS_TANDEM_FAMILY +
    LOCALIZED_CHIMERA_EXON diagnostic flags.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class V13ExonRNN(nn.Module):
    """2-layer BiGRU + 4D Clock FiLM + Attention Pooling + Hypersphere Margin."""

    def __init__(
        self,
        input_dim: int,
        macro_dim: int,
        clock_dim: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        tau: float = 0.10,
        veto_idx: int = 12,
    ) -> None:
        super().__init__()
        self.veto_idx = veto_idx
        self.out_dim = hidden_dim * 2
        self.tau = tau

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.film_gamma = nn.Linear(clock_dim, self.out_dim)
        self.film_beta = nn.Linear(clock_dim, self.out_dim)

        self.exon_head = nn.Sequential(
            nn.Linear(self.out_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

        self.attention = nn.Sequential(
            nn.Linear(self.out_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        self.macro_proj = nn.Sequential(
            nn.Linear(macro_dim + clock_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, self.out_dim),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(macro_dim + clock_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, self.out_dim),
            nn.Sigmoid(),
        )

        self.w_pos = nn.Parameter(torch.randn(self.out_dim))
        self.w_neg = nn.Parameter(torch.randn(self.out_dim))
        nn.init.normal_(self.w_pos, std=0.02)
        nn.init.normal_(self.w_neg, std=0.02)

        self.margin_net = nn.Sequential(
            nn.Linear(macro_dim + clock_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )
        self.margin_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        clock_std: torch.Tensor,
        v_macro: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.veto_idx >= 0:
            x_seq = torch.cat([x[:, :, : self.veto_idx], x[:, :, self.veto_idx + 1 :]], dim=-1)
        else:
            x_seq = x

        packed = nn.utils.rnn.pack_padded_sequence(
            x_seq, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        gru_out, _ = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(gru_out, batch_first=True)

        lengths_dev = lengths.to(x.device)
        mask = torch.arange(outputs.size(1), device=x.device).unsqueeze(0) < lengths_dev.unsqueeze(1)
        c_sig = 2.0 * torch.sigmoid(clock_std.to(x.device).float()) - 1.0

        gamma = self.film_gamma(c_sig).unsqueeze(1)
        beta = self.film_beta(c_sig).unsqueeze(1)
        outputs = outputs * (1.0 + gamma) + beta
        outputs = outputs * mask.unsqueeze(-1)

        exon_logits = self.exon_head(outputs).squeeze(-1)

        scores = self.attention(outputs).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        e_seq = torch.sum(weights.unsqueeze(-1) * outputs, dim=1)

        macro_in = torch.cat([v_macro.to(x.device).float(), c_sig], dim=-1)
        g = self.gate_net(macro_in)
        e_macro = self.macro_proj(macro_in)
        e_final = (1.0 - g) * e_seq + g * e_macro

        e_norm = F.normalize(e_final, p=2, dim=-1)
        w_pos_norm = F.normalize(self.w_pos, p=2, dim=0)
        w_neg_norm = F.normalize(self.w_neg, p=2, dim=0)
        similarity = (
            torch.sum(e_norm * w_pos_norm.unsqueeze(0), dim=-1)
            - torch.sum(e_norm * w_neg_norm.unsqueeze(0), dim=-1)
        )

        m_d = self.margin_scale * self.margin_net(macro_in).squeeze(-1)
        logit_trans = (similarity - m_d) / self.tau
        return logit_trans, exon_logits, weights, m_d, similarity


def assign_v13_policy(
    p_trans: float,
    p_exons: np.ndarray,
    delta_paralog_whole: Optional[float] = None,
    delta_paralog_exons: Optional[np.ndarray] = None,
    is_tandem_caution: float = 0.0,
) -> Dict[str, object]:
    """Assign calibrated V13 tier and explicit diagnostic flags."""
    if p_trans >= 0.80:
        tier = "Tier1_HighConf"
    elif p_trans >= 0.50:
        tier = "Tier2_ModerateConf"
    elif p_trans >= 0.25:
        tier = "Tier3_Borderline"
    else:
        tier = "Tier4_ConfirmedDecoy"

    flags: List[str] = []
    if (
        is_tandem_caution >= 0.5
        and delta_paralog_whole is not None
        and abs(delta_paralog_whole) < 0.05
    ):
        flags.append("AMBIGUOUS_TANDEM_FAMILY")

    chimera_exons: List[int] = []
    if p_trans >= 0.50 and len(p_exons) >= 3:
        for i in range(len(p_exons)):
            low_p = float(p_exons[i]) < 0.20
            low_dp = delta_paralog_exons is not None and float(delta_paralog_exons[i]) <= 0.0
            if low_p or low_dp:
                chimera_exons.append(i + 1)
        if 1 <= len(chimera_exons) <= max(2, len(p_exons) // 3):
            flags.append("LOCALIZED_CHIMERA_EXON")

    return {
        "tier": tier,
        "flags": flags,
        "chimera_exons": chimera_exons,
    }
