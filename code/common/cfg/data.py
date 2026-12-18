"""ミニGPT の学習データ(民法の条文を文字 ID の列にする)と、ミニバッチの切り出し(cfg 版)。

部品と初出の回(すべて 第7回 lesson7_mini_gpt.py):
    build_data, get_batch      データとミニバッチ

使う項目:cfg.data.val_every, cfg.data.batch_size, cfg.model.block_size
"""
from __future__ import annotations

import sys

import torch

from common.paths import path_of


def build_data(cfg) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """条文を読み、文字を ID にして、学習用・検証用のテンソルと語彙を返す。
    初出:第7回 lesson7_mini_gpt.py"""
    txt = path_of(cfg.paths.law_txt)
    if not txt.exists():
        sys.exit(f"{txt} がありません。先に lesson7_prepare_data.py を実行してください。")
    every = cfg.data.val_every                  # 条文の val_every 個に1個を検証用にする
    lines = txt.read_text(encoding="utf-8").splitlines()
    train_lines = [l for i, l in enumerate(lines) if i % every != every - 1]
    val_lines = [l for i, l in enumerate(lines) if i % every == every - 1]
    # 語彙は学習データから作る。検証データだけにある文字は <unk> にする
    vocab = ["<unk>"] + sorted(set("\n".join(train_lines) + "\n"))
    stoi = {c: i for i, c in enumerate(vocab)}
    encode = lambda ls: torch.tensor([stoi.get(c, 0) for c in "\n".join(ls) + "\n"])
    return encode(train_lines), encode(val_lines), vocab


def get_batch(data: torch.Tensor, cfg, batch_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """ランダムな位置から長さ block_size の入力と、1文字ずらした正解を切り出す。
    batch_size を省くと cfg.data.batch_size を使う。
    初出:第7回 lesson7_mini_gpt.py"""
    T = cfg.model.block_size
    n = cfg.data.batch_size if batch_size is None else batch_size
    ix = torch.randint(len(data) - T - 1, (n,))
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y
