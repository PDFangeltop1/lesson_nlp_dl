"""GPT-2 型と Llama 型を設定で切り替えられる GPT のモデル(cfg 版)。

部品と初出の回(すべて 第8回 lesson8_gpt2_vs_llama.py):
    RMSNorm, rope_tables, apply_rope, make_norm   Llama 型の部品(正規化・RoPE)
    Block, GPT                                    モデル(SwiGLU を含む)
    init_weights                                  GPT-2 と同じ初期化(lesson8_objectives.py のモデルも使う)

設定の値はコードに書かず、YAML を読んだ cfg から受け取る。使う項目:
    cfg.model.block_size, d_model, num_heads, num_layers, ffn_hidden, swiglu_hidden, dropout, init_std, eps, rope_base
    cfg.variant.rmsnorm, swiglu, rope, bias
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== 部品 ====================
class RMSNorm(nn.Module):
    """平均を引かず、二乗平均の平方根で割るだけの正規化(β もない)。"""

    def __init__(self, d: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x / sqrt(mean(x^2)) * γ"""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tables(T: int, dk: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE の cos・sin の表 (T, dk/2) を作る(base は RoPE の底)。"""
    theta = base ** (-torch.arange(0, dk, 2).float() / dk)
    ang = torch.arange(T).float()[:, None] * theta[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, h, T, dk) の隣り合う2次元ずつを、位置に応じて回転させる。"""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    """設定に応じて GPT-2 型・Llama 型を切り替えられる Pre-norm ブロック。"""

    def __init__(self, cfg) -> None:
        super().__init__()
        m, v = cfg.model, cfg.variant
        d, bias = m.d_model, v.bias
        self.n1, self.n2 = make_norm(cfg), make_norm(cfg)
        self.rope, self.swiglu = v.rope, v.swiglu
        self.num_heads, self.dropout = m.num_heads, m.dropout
        self.qkv = nn.Linear(d, 3 * d, bias=bias)
        self.proj = nn.Linear(d, d, bias=bias)
        if v.swiglu:
            self.w_gate = nn.Linear(d, m.swiglu_hidden, bias=bias)
            self.w_up = nn.Linear(d, m.swiglu_hidden, bias=bias)
            self.w_down = nn.Linear(m.swiglu_hidden, d, bias=bias)
        else:
            self.fc = nn.Linear(d, m.ffn_hidden, bias=bias)
            self.fc_out = nn.Linear(m.ffn_hidden, d, bias=bias)
        self.drop = nn.Dropout(m.dropout)

    def ffn(self, x: torch.Tensor) -> torch.Tensor:
        """SwiGLU: W_down(SiLU(W_gate x) ⊙ W_up x)、または GELU の2層 MLP。"""
        if self.swiglu:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return self.fc_out(F.gelu(self.fc(x)))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """因果マスク付き Attention と FFN を、残差でつなぐ。"""
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.num_heads, -1).transpose(1, 2) for t in (q, k, v))
        if self.rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(o.transpose(1, 2).reshape(B, T, d)))
        return x + self.drop(self.ffn(self.n2(x)))


class GPT(nn.Module):
    """RoPE を使うときは位置埋め込みを持たない。出力層は埋め込みと重み共有。"""

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        m = cfg.model
        self.block_size = m.block_size
        self.tok = nn.Embedding(vocab_size, m.d_model)
        self.pos = None if cfg.variant.rope else nn.Embedding(m.block_size, m.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(m.num_layers)])
        self.norm = make_norm(cfg)
        self.head = nn.Linear(m.d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        init_weights(self, m.init_std)
        cos, sin = rope_tables(m.block_size, m.d_model // m.num_heads, m.rope_base)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, T) → logits (B, T, V)"""
        T = idx.size(1)
        x = self.tok(idx)
        if self.pos is not None:
            x = x + self.pos(torch.arange(T))
        for b in self.blocks:
            x = b(x, self.cos[:T], self.sin[:T])
        return self.head(self.norm(x))


def make_norm(cfg) -> nn.Module:
    """設定に応じて RMSNorm か LayerNorm を作る(LayerNorm の eps は PyTorch の既定値 1e-5)。"""
    d = cfg.model.d_model
    return RMSNorm(d, cfg.model.eps) if cfg.variant.rmsnorm else nn.LayerNorm(d)


def init_weights(model: nn.Module, std: float) -> None:
    """GPT-2 と同じ初期化:Linear・Embedding を標準偏差 std の正規分布、バイアスを0にする。"""
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=std)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)
