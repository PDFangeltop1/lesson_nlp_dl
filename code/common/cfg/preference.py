"""好み(preference)の学習の部品:好みの組の変換、回答の対数確率、報酬モデル、Bradley-Terry と DPO の損失(cfg 版)。

入っている部品(すべて 初出:第11回 lesson11_rlhf_dpo.py):
  encode_pairs、seq_logprob、RewardModel(forward もふくむ)、bt_loss、dpo_loss
  pref_metrics(2026-12-29 に val_phase から切り出した。補講11b でも使う)

モデルの種類によらない部品:bt_loss、dpo_loss、pref_metrics(log π の数字だけを受け取る)。
ミニGPT 専用の部品:encode_pairs、seq_logprob、RewardModel(オープンモデル用は補講11b のコードにある)。

encode_pairs は cfg を受け取る(例の長さ cfg.model.block_size)。RewardModel の幅は、渡されたモデルから読む。
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.cfg.legal_sft import IGNORE, encode_example
from common.cfg.minigpt import MiniGPT


def encode_pairs(pairs: list, stoi: dict, cfg) -> tuple[torch.Tensor, ...]:
    """組を、chosen と rejected の (入力, 正解) にする。プロンプトの位置の正解は IGNORE(第10回と同じ)。
    初出:第11回 lesson11_rlhf_dpo.py"""
    xc, yc = zip(*[encode_example(p, c, stoi, True, cfg) for _, p, c, _ in pairs])
    xr, yr = zip(*[encode_example(p, r, stoi, True, cfg) for _, p, _, r in pairs])
    return torch.stack(xc), torch.stack(yc), torch.stack(xr), torch.stack(yr)


def seq_logprob(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """回答の部分の対数確率の合計 log π(回答|プロンプト) を、例ごとに返す (B,)。
    初出:第11回 lesson11_rlhf_dpo.py"""
    logits, _ = model(x)
    logp = F.log_softmax(logits, dim=-1)
    mask = y != IGNORE
    tok = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (tok * mask).sum(-1)


class RewardModel(nn.Module):
    """報酬モデル:事前学習済みのミニGPTの本体 + スカラーを出す線形層。回答の最後の文字の位置で報酬を読む。
    初出:第11回 lesson11_rlhf_dpo.py"""

    def __init__(self, base: MiniGPT) -> None:
        super().__init__()
        self.body = copy.deepcopy(base)
        self.value = nn.Linear(base.tok_emb.embedding_dim, 1)
        nn.init.zeros_(self.value.weight)            # 最初はすべての回答に報酬 0 → 初期損失 = ln 2
        nn.init.zeros_(self.value.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x: (B, T)。y から回答の最後(改行)の位置を求め、その位置の隠れ状態から報酬 (B,) を出す。
        初出:第11回 lesson11_rlhf_dpo.py"""
        b = self.body
        h = b.drop(b.tok_emb(x) + b.pos_emb(torch.arange(x.size(1))))
        for blk in b.blocks:
            h = blk(h)
        h = b.ln_f(h)
        last = (y != IGNORE).long().cumsum(-1).argmax(-1)   # 損失がかかる最後の位置(= 改行を予測する位置)
        return self.value(h[torch.arange(x.size(0)), last]).squeeze(-1)


def bt_loss(r_c: torch.Tensor, r_r: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry の損失:-log σ(r(chosen) - r(rejected))。
    初出:第11回 lesson11_rlhf_dpo.py"""
    return -F.logsigmoid(r_c - r_r).mean()


def dpo_loss(pc, pr, rc, rr, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """DPO の損失と、暗黙の報酬の差。pc/pr: 方策の log π、rc/rr: 参照モデルの log π_ref。
    初出:第11回 lesson11_rlhf_dpo.py"""
    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin).mean(), margin


def pref_metrics(pc: torch.Tensor, pr: torch.Tensor, rc: torch.Tensor, rr: torch.Tensor) -> dict:
    """好みの正解率(log π(chosen) > log π(rejected) の割合)と、参照モデルからの log π の変化の平均を返す。
    pc/pr: 方策の log π、rc/rr: 参照モデルの log π(どれも組ごと (B,))。
    初出:第11回 lesson11_rlhf_dpo.py(val_phase)"""
    return {"好みの正解率": (pc > pr).float().mean().item(),
            "Δlogπ(chosen)": (pc - rc).mean().item(),
            "Δlogπ(rejected)": (pr - rr).mean().item()}
