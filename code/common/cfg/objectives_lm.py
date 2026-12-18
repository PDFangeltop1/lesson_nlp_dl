"""因果マスクの有無で GPT 型(CLM)と BERT 型(MLM)を切り替えられる言語モデル(cfg 版)。

部品と初出の回(すべて 第8回 lesson8_objectives.py):
    Block, LM    モデル(causal=True で GPT 型、False で BERT 型)
    初期化は common.cfg.llama の init_weights を使う(同じ関数)

設定の値はコードに書かず、YAML を読んだ cfg から受け取る。使う項目:
    cfg.model.block_size, d_model, num_heads, num_layers, ffn_hidden, dropout, init_std
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.cfg.llama import init_weights


# ==================== モデル ====================
class Block(nn.Module):
    """Pre-LN の Transformer ブロック(PyTorch の SDPA を使う。causal で因果マスクの有無を切り替える)。"""

    def __init__(self, causal: bool, cfg) -> None:
        super().__init__()
        m = cfg.model
        d, h = m.d_model, m.ffn_hidden
        self.causal, self.num_heads, self.dropout = causal, m.num_heads, m.dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, d))
        self.drop = nn.Dropout(m.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d) → (B, T, d)"""
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.num_heads, -1).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(o.transpose(1, 2).reshape(B, T, d)))
        return x + self.drop(self.ffn(self.ln2(x)))


class LM(nn.Module):
    """causal=True なら GPT 型(デコーダのみ)、False なら BERT 型(エンコーダのみ)。それ以外は同じ。"""

    def __init__(self, vocab_size: int, causal: bool, cfg) -> None:
        super().__init__()
        m = cfg.model
        self.tok = nn.Embedding(vocab_size, m.d_model)
        self.pos = nn.Embedding(m.block_size, m.d_model)
        self.blocks = nn.ModuleList([Block(causal, cfg) for _ in range(m.num_layers)])
        self.ln_f = nn.LayerNorm(m.d_model)
        self.head = nn.Linear(m.d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        init_weights(self, m.init_std)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, T) → logits (B, T, V)"""
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))
