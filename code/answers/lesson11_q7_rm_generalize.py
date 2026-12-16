"""第11回 応用7:報酬モデルの汎化を改善する方法を比べる。

講義の設定(事前学習モデルの本体、300 ステップ、学習率 3e-4)と、次の変更を比べる。
  ステップを減らす / 学習率を下げる / 本体を固定して value 層だけ学習 / 本体を SFT モデルにする
評価:学習用の先頭 60 組と評価用 60 組での好みの正解率、Best-of-8 の条文の正解率。
Best-of-8 の候補(SFT モデルのサンプル)は全設定で共通にして、選び方の違いだけを比べる。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402
import lesson10_sft as s  # noqa: E402
import lesson11_rlhf_dpo as L  # noqa: E402

# ==================== 設定 ====================
VALUE_ONLY_LR = 1e-3       # value 層だけ学習するときの学習率(パラメータが少ないので大きめ)
SETTINGS = [               # (名前, 本体, ステップ数, 学習率, 本体を固定するか)
    ("講義の設定", "base", L.RM_STEPS, L.RM_LR, False),
    ("ステップ 100", "base", 100, L.RM_LR, False),
    ("学習率 3e-5", "base", L.RM_STEPS, 3e-5, False),
    ("value 層だけ", "base", L.RM_STEPS, VALUE_ONLY_LR, True),
    ("本体を SFT モデルに", "sft", L.RM_STEPS, L.RM_LR, False),
]


def train_rm(body: g.MiniGPT, enc: tuple, steps: int, lr: float, freeze: bool) -> L.RewardModel:
    """講義の train_reward_model と同じ手順で、ステップ数・学習率・固定を変えて学習する。"""
    torch.manual_seed(L.SEED)
    rm = L.RewardModel(body)
    if freeze:
        for p in rm.body.parameters():
            p.requires_grad_(False)
    rm.train()
    opt = torch.optim.AdamW([p for p in rm.parameters() if p.requires_grad], lr=lr, weight_decay=g.WEIGHT_DECAY)
    xc, yc, xr, yr = enc
    for _ in range(steps):
        ix = torch.randint(len(xc), (L.RM_BATCH,))
        loss = L.bt_loss(rm(xc[ix], yc[ix]), rm(xr[ix], yr[ix]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), g.GRAD_CLIP)
        opt.step()
    rm.eval()
    return rm


@torch.no_grad()
def pref_acc(rm: L.RewardModel, pairs: list, stoi: dict) -> float:
    """r(chosen) > r(rejected) の割合。"""
    xc, yc, xr, yr = L.encode_pairs(pairs, stoi)
    return (rm(xc, yc) > rm(xr, yr)).float().mean().item()


@torch.no_grad()
def make_candidates(sft, pairs: list, stoi: dict, itos: list) -> list:
    """評価用の各質問で、SFT モデルから BON_N 個サンプリングする(全設定で共通)。"""
    torch.manual_seed(L.SEED)
    cands = []
    for _, p, c, _ in pairs:
        outs = L.sample_answer(sft, p, stoi, itos, {"kind": "sample", "temperature": L.SAMPLE_TEMP}, L.BON_N)
        enc = [s.encode_example(p, a + s.EOS, stoi, True) for a in outs]
        cands.append((outs, torch.stack([x for x, _ in enc]), torch.stack([y for _, y in enc]), c.rstrip(s.EOS)))
    return cands


@torch.no_grad()
def best_of_n(rm: L.RewardModel, cands: list) -> float:
    """報酬が最大の候補が、条文と一致した割合。"""
    return sum(outs[int(rm(x, y).argmax())] == truth for outs, x, y, truth in cands) / len(cands)


def main() -> None:
    """5つの設定で報酬モデルを学習し、比べる。"""
    base, vocab, _ = g.load_model()
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, _, _ = g.build_data()
    data = s.build_sft_data(LOG_FLAG=False)
    sft = L.get_sft_model(base, data, stoi, pre_train)
    torch.manual_seed(L.SEED)
    pref = L.build_pref_data(sft, data, stoi, vocab)
    enc = L.encode_pairs(pref["train"], stoi)
    cands = make_candidates(sft, pref["held"], stoi, vocab)
    first = sum(outs[0] == t for outs, _, _, t in cands) / len(cands)
    oracle = sum(t in outs for outs, _, _, t in cands) / len(cands)
    print(f"候補:評価用 {len(cands)} 問 × {L.BON_N} 個。サンプル1個目の正解率 {first:.0%}、8個のどれかが正解 {oracle:.0%}")
    print(f"\n{'設定':<16}{'train 好み':>10}{'held 好み':>10}{'Best-of-8':>11}{'時間':>8}")
    for name, body, steps, lr, freeze in SETTINGS:
        t0 = time.time()
        rm = train_rm(base if body == "base" else sft, enc, steps, lr, freeze)
        tr = pref_acc(rm, pref["train"][:L.EVAL_N], stoi)
        he = pref_acc(rm, pref["held"], stoi)
        print(f"{name:<16}{tr:>10.0%}{he:>10.0%}{best_of_n(rm, cands):>11.0%}{time.time() - t0:>7.0f}秒")


if __name__ == "__main__":
    main()
