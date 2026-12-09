"""第8回:GPT-2 型のブロックと Llama 型のブロックを、同じデータ・同じ条件で比べる

Llama 型の変更点(第6回で学んだ部品):
    LayerNorm → RMSNorm、GELU の FFN → SwiGLU(パラメータ数を揃える)、学習型の位置埋め込み → RoPE、バイアスなし
1つずつ入れ替えた場合も比べる。

実行方法:review_nlp_dl フォルダで(先に lesson7_prepare_data.py を実行しておく)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson8_gpt2_vs_llama.py
実行時間:CPU で約27分(5種類 × 約5〜6分)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lesson7_mini_gpt as g  # noqa: E402  データの読み込みだけ使う

# ==================== 設定 ====================
SEED = 0
BLOCK_SIZE = 128         # 系列の長さ
D_MODEL = 128            # 埋め込みの次元
NUM_HEADS = 4            # ヘッド数(1ヘッド 32 次元)
NUM_LAYERS = 4           # ブロックの数
FFN_HIDDEN = 4 * D_MODEL                     # GELU の FFN の中間次元
SWIGLU_HIDDEN = int(8 * D_MODEL / 3)         # SwiGLU の中間次元(重み3つでパラメータ数を揃える)
ROPE_BASE = 10000.0      # RoPE の底
DROPOUT = 0.1            # ドロップアウト率
INIT_STD = 0.02          # 重みの初期化の標準偏差(第7回と同じ)
TRAIN_STEPS = 2000       # 学習ステップ数
BATCH_SIZE = 32          # バッチサイズ
LEARNING_RATE = 1e-3     # 学習率の最大値
WARMUP_STEPS = 100       # ウォームアップ
LOG_INTERVAL = 500       # ログの間隔
EVAL_BATCHES = 50        # 評価に使うバッチ数
EPS = 1e-5               # 正規化の分母に足す小さな値
VARIANTS = {             # 名前: (RMSNorm, SwiGLU, RoPE, バイアスあり)
    "GPT-2 型":   (False, False, False, True),
    "+RMSNorm":  (True,  False, False, True),
    "+SwiGLU":   (False, True,  False, True),
    "+RoPE":     (False, False, True,  True),
    "Llama 型":   (True,  True,  True,  False),
}


# ==================== 部品 ====================
class RMSNorm(nn.Module):
    """平均を引かず、二乗平均の平方根で割るだけの正規化(β もない)。"""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x / sqrt(mean(x^2)) * γ"""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * self.weight


def rope_tables(T: int, dk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE の cos・sin の表 (T, dk/2) を作る。"""
    theta = ROPE_BASE ** (-torch.arange(0, dk, 2).float() / dk)
    ang = torch.arange(T).float()[:, None] * theta[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, h, T, dk) の隣り合う2次元ずつを、位置に応じて回転させる。"""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    """設定に応じて GPT-2 型・Llama 型を切り替えられる Pre-norm ブロック。"""

    def __init__(self, rms: bool, swiglu: bool, rope: bool, bias: bool) -> None:
        super().__init__()
        Norm = RMSNorm if rms else nn.LayerNorm
        self.n1, self.n2 = Norm(D_MODEL), Norm(D_MODEL)
        self.rope, self.swiglu = rope, swiglu
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL, bias=bias)
        self.proj = nn.Linear(D_MODEL, D_MODEL, bias=bias)
        if swiglu:
            self.w_gate = nn.Linear(D_MODEL, SWIGLU_HIDDEN, bias=bias)
            self.w_up = nn.Linear(D_MODEL, SWIGLU_HIDDEN, bias=bias)
            self.w_down = nn.Linear(SWIGLU_HIDDEN, D_MODEL, bias=bias)
        else:
            self.fc = nn.Linear(D_MODEL, FFN_HIDDEN, bias=bias)
            self.fc_out = nn.Linear(FFN_HIDDEN, D_MODEL, bias=bias)
        self.drop = nn.Dropout(DROPOUT)

    def ffn(self, x: torch.Tensor) -> torch.Tensor:
        """SwiGLU: W_down(SiLU(W_gate x) ⊙ W_up x)、または GELU の2層 MLP。"""
        if self.swiglu:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return self.fc_out(F.gelu(self.fc(x)))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """因果マスク付き Attention と FFN を、残差でつなぐ。"""
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, NUM_HEADS, -1).transpose(1, 2) for t in (q, k, v))
        if self.rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=DROPOUT if self.training else 0.0)
        x = x + self.drop(self.proj(o.transpose(1, 2).reshape(B, T, d)))
        return x + self.drop(self.ffn(self.n2(x)))


class GPT(nn.Module):
    """RoPE を使うときは位置埋め込みを持たない。出力層は埋め込みと重み共有。"""

    def __init__(self, vocab_size: int, rms: bool, swiglu: bool, rope: bool, bias: bool) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab_size, D_MODEL)
        self.pos = None if rope else nn.Embedding(BLOCK_SIZE, D_MODEL)
        self.blocks = nn.ModuleList([Block(rms, swiglu, rope, bias) for _ in range(NUM_LAYERS)])
        self.norm = (RMSNorm if rms else nn.LayerNorm)(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        init_weights(self)
        cos, sin = rope_tables(BLOCK_SIZE, D_MODEL // NUM_HEADS)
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


def init_weights(model: nn.Module) -> None:
    """GPT-2 と同じ初期化:Linear・Embedding を標準偏差 INIT_STD の正規分布、バイアスを0にする。"""
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=INIT_STD)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)


# ==================== 各フェーズ ====================
def batch(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ランダムな位置から入力と1文字ずらした正解を切り出す。"""
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    w = torch.stack([data[i:i + BLOCK_SIZE + 1] for i in ix])
    return w[:, :-1], w[:, 1:]


def lr_at(step: int) -> float:
    """ウォームアップ → コサイン減衰(最大値の 1/10 まで)。"""
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    p = (step - WARMUP_STEPS) / (TRAIN_STEPS - WARMUP_STEPS)
    return 0.1 * LEARNING_RATE + 0.45 * LEARNING_RATE * (1 + math.cos(math.pi * p))


def train_phase(name: str, cfg: tuple, train: torch.Tensor, V: int) -> tuple[GPT, float]:
    """1つの設定で学習し、モデルと学習時間を返す。"""
    torch.manual_seed(SEED)
    model = GPT(V, *cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.1)
    t0 = time.time()
    for step in range(TRAIN_STEPS):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step)
        x, y = batch(train)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % LOG_INTERVAL == 0 or step == TRAIN_STEPS - 1:
            print(f"[{name}] step {step:5d}  loss {loss.item():.3f}  ({time.time() - t0:.0f}秒)")
    return model, time.time() - t0


@torch.no_grad()
def val_phase(model: GPT, data: torch.Tensor, V: int) -> float:
    """固定した乱数で選んだ EVAL_BATCHES 個のバッチの平均損失(どのモデルも同じバッチ)。"""
    model.eval()
    torch.manual_seed(SEED + 1)
    losses = [F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1)).item()
              for x, y in (batch(data) for _ in range(EVAL_BATCHES))]
    return sum(losses) / len(losses)


def visualize(rows: list[tuple]) -> None:
    """比較の表を表示する。"""
    print(f"\n{'モデル':<10} {'パラメータ数':>10} {'学習損失':>8} {'検証損失':>8} {'検証PPL':>8} {'学習時間':>8}")
    for name, n, tr, va, sec in rows:
        print(f"{name:<10} {n:>12,} {tr:>9.3f} {va:>9.3f} {math.exp(va):>9.2f} {sec:>7.0f}秒")


def main() -> None:
    """5種類の設定で学習・評価して比べる。"""
    train, val, vocab = g.build_data()
    V = len(vocab)
    rows = []
    for name, cfg in VARIANTS.items():
        model, sec = train_phase(name, cfg, train, V)
        n = sum(p.numel() for p in model.parameters())
        rows.append((name, n, val_phase(model, train, V), val_phase(model, val, V), sec))
    visualize(rows)


if __name__ == "__main__":
    main()
