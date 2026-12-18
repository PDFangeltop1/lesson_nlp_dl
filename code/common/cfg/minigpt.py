"""ミニGPT(文字単位の GPT)のモデルと、重みの保存・読み込み(cfg 版)。

部品と初出の回(すべて 第7回 lesson7_mini_gpt.py):
    CausalSelfAttention, FFN, Block, MiniGPT    モデル
    save_model, load_model                      重みの保存・読み込み

設定の値はコードに書かず、YAML を読んだ cfg から受け取る。使う項目:
    cfg.model.block_size, d_model, num_heads, num_layers, ffn_mult, dropout, init_std
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ==================== モデル ====================
class CausalSelfAttention(nn.Module):
    """因果マスク付きのマルチヘッド Self-Attention(第5・6回の式をそのまま書く)。
    初出:第7回 lesson7_mini_gpt.py"""

    def __init__(self, cfg) -> None:
        super().__init__()
        m = cfg.model
        self.num_heads = m.num_heads                 # KV キャッシュ(第9回)がモデルから読めるように持っておく
        self.qkv = nn.Linear(m.d_model, 3 * m.d_model)   # Q,K,V をまとめて1回で計算
        self.proj = nn.Linear(m.d_model, m.d_model)      # W_O
        self.drop_attn = nn.Dropout(m.dropout)
        self.drop_out = nn.Dropout(m.dropout)
        mask = torch.tril(torch.ones(m.block_size, m.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask)           # 学習しないが、モデルと一緒に保存・移動する

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d) → (B, T, d)"""
        B, T, d = x.shape
        h, dk = self.num_heads, d // self.num_heads
        q, k, v = self.qkv(x).split(d, dim=-1)                       # 各 (B, T, d)
        q, k, v = (t.view(B, T, h, dk).transpose(1, 2) for t in (q, k, v))  # (B, h, T, dk)
        s = q @ k.transpose(-2, -1) / math.sqrt(dk)                  # (B, h, T, T)
        s = s.masked_fill(~self.mask[:T, :T], float("-inf"))        # 未来を見ない
        a = self.drop_attn(F.softmax(s, dim=-1))
        o = (a @ v).transpose(1, 2).reshape(B, T, d)                 # ヘッドをつなぐ
        return self.drop_out(self.proj(o))


class FFN(nn.Module):
    """位置ごとの2層 MLP(GELU)。
    初出:第7回 lesson7_mini_gpt.py"""

    def __init__(self, cfg) -> None:
        super().__init__()
        m = cfg.model
        self.fc = nn.Linear(m.d_model, m.ffn_mult * m.d_model)
        self.proj = nn.Linear(m.ffn_mult * m.d_model, m.d_model)
        self.drop = nn.Dropout(m.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d) → (B, T, d)"""
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LN の Transformer ブロック。
    初出:第7回 lesson7_mini_gpt.py"""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.model.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.model.d_model)
        self.ffn = FFN(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """残差ストリームに Attention と FFN の出力を足していく。"""
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """文字単位の GPT:埋め込み → ブロック × L → LayerNorm → 出力層。
    初出:第7回 lesson7_mini_gpt.py"""

    def __init__(self, vocab_size: int, cfg) -> None:
        super().__init__()
        m = cfg.model
        self.block_size, self.init_std = m.block_size, m.init_std
        self.tok_emb = nn.Embedding(vocab_size, m.d_model)
        self.pos_emb = nn.Embedding(m.block_size, m.d_model)   # 学習型の位置埋め込み
        self.drop = nn.Dropout(m.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(m.num_layers)])
        self.ln_f = nn.LayerNorm(m.d_model)
        self.head = nn.Linear(m.d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight             # 重み共有(weight tying)
        self.apply(self._init_weights)
        # 残差に足し込む出力層は、層の数に応じて小さく初期化する(GPT-2)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=m.init_std / math.sqrt(2 * m.num_layers))

    def _init_weights(self, m: nn.Module) -> None:
        """Linear と Embedding を平均0・標準偏差 init_std で初期化する。"""
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=self.init_std)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B, T) の文字ID → ロジット (B, T, V) と(正解があれば)損失。"""
        B, T = idx.shape
        assert T <= self.block_size, f"入力長 {T} が BLOCK_SIZE {self.block_size} を超えています"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, n: int, temperature: float, top_k: int) -> torch.Tensor:
        """1文字ずつ予測して後ろにつなげる(自己回帰生成)。"""
        for _ in range(n):
            ctx = idx[:, -self.block_size:]               # 長すぎたら最後の block_size 文字だけ
            logits, _ = self(ctx)
            logits = logits[:, -1] / temperature          # 最後の位置の予測だけ使う
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# ==================== 保存・読み込み ====================
def save_model(model: nn.Module, vocab: list[str], history: dict, path: Path) -> None:
    """重み・語彙・学習履歴を path に保存する。
    初出:第7回 lesson7_mini_gpt.py"""
    path.parent.mkdir(parents=True, exist_ok=True)  # models/lessonN/ がなければ作る
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "history": history}, path)
    log.info("保存しました: %s", path)


def load_model(cfg, path: Path) -> tuple[MiniGPT, list[str], dict]:
    """path に保存したモデルを読み込む(モデルの形は cfg.model で決める)。
    初出:第7回 lesson7_mini_gpt.py"""
    ckpt = torch.load(path)
    model = MiniGPT(len(ckpt["vocab"]), cfg)
    model.load_state_dict(ckpt["state_dict"])
    log.info("読み込みました: %s", path)
    return model, ckpt["vocab"], ckpt["history"]
