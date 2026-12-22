"""ミニGPT の学習の部品:学習率のスケジュール、AdamW の作り方、途中の損失の見積もり(cfg 版)。

部品と初出の回(すべて 第7回 lesson7_mini_gpt.py):
    lr_at, make_optimizer, estimate_loss

使う項目:cfg.train.train_steps, max_lr, min_lr, warmup_steps, weight_decay, betas, eval_batches
(grad_clip も cfg.train に置く。学習の繰り返しを書く各回のコードが使う)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from common.cfg.data import get_batch


def lr_at(step: int, cfg, total: int | None = None) -> float:
    """ウォームアップ(線形)→ コサイン減衰の学習率。
    最後の学習率は、train.min_lr(値そのもの。第7回など)か train.min_lr_ratio(最大値の何倍か。第8回)で決める。
    全ステップ数は total を渡せばそれを、省けば train.train_steps を使う(補講10b は、データの数とエポック数から決まるので渡す)。
    初出:第7回 lesson7_mini_gpt.py。第8回の講義2本と補講10b の lr_at もここにまとめた"""
    t = cfg.train
    if step < t.warmup_steps:
        return t.max_lr * (step + 1) / t.warmup_steps
    r = getattr(t, "min_lr_ratio", None)
    if r is not None:                                # 第8回の書き方(計算の順番も第8回と同じ)
        lr, warm = t.max_lr, t.warmup_steps
        p = (step - warm) / ((t.train_steps if total is None else total) - warm)
        return r * lr + (1 - r) / 2 * lr * (1 + math.cos(math.pi * p))
    progress = (step - t.warmup_steps) / max(1, (t.train_steps if total is None else total) - t.warmup_steps)
    return t.min_lr + 0.5 * (t.max_lr - t.min_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    """2次元以上の重みだけに重み減衰をかける AdamW を作る(バイアス・LayerNorm は除く)。
    初出:第7回 lesson7_mini_gpt.py"""
    t = cfg.train
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    decay = [p for p in params.values() if p.dim() >= 2]
    no_decay = [p for p in params.values() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": t.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=t.max_lr, betas=tuple(t.betas))


@torch.no_grad()
def estimate_loss(model: nn.Module, data: torch.Tensor, cfg) -> float:
    """ランダムな eval_batches 個のバッチで平均損失を見積もる(途中経過用)。
    初出:第7回 lesson7_mini_gpt.py"""
    model.eval()
    losses = [model(*get_batch(data, cfg))[1].item() for _ in range(cfg.train.eval_batches)]
    model.train()
    return sum(losses) / len(losses)
