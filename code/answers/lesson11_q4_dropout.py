"""第11回 基礎4:方策を train()(ドロップアウトあり)にすると、DPO の step 0 の損失が ln 2 からずれるかを測る。

重みは更新しない。SFT モデルの写しを方策にして、参照モデル(eval、ドロップアウトなし)と比べる。
"""
from __future__ import annotations

import copy
import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402
import lesson10_sft as s  # noqa: E402
import lesson11_rlhf_dpo as L  # noqa: E402

# ==================== 設定 ====================
NUM_PAIRS = 16            # 1バッチの組の数(講義の DPO_BATCH と同じ)
NUM_REPEATS = 5           # 同じバッチで、ドロップアウトの乱数を変えて測る回数
BETA = 0.1                # 講義の DPO β=0.1 と同じ


@torch.no_grad()
def measure(policy, ref, enc: tuple, seed: int) -> tuple[float, float, float]:
    """1バッチで DPO の損失と、Δlogπ(chosen)・Δlogπ(rejected) の平均を返す。"""
    torch.manual_seed(seed)
    xc, yc, xr, yr = (t[:NUM_PAIRS] for t in enc)
    pc, pr = L.seq_logprob(policy, xc, yc), L.seq_logprob(policy, xr, yr)
    rc, rr = L.seq_logprob(ref, xc, yc), L.seq_logprob(ref, xr, yr)
    loss, _ = L.dpo_loss(pc, pr, rc, rr, BETA)
    return loss.item(), (pc - rc).mean().item(), (pr - rr).mean().item()


def check_phase() -> None:
    """eval と train の方策で、step 0 の損失を比べる。"""
    base, vocab, _ = g.load_model()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, _, _ = g.build_data()
    data = s.build_sft_data(LOG_FLAG=False)
    sft = L.get_sft_model(base, data, stoi, pre_train)
    torch.manual_seed(L.SEED)
    pref = L.build_pref_data(sft, data, stoi, vocab)
    enc = L.encode_pairs(pref["train"], stoi)
    policy = copy.deepcopy(sft)
    print(f"ln 2 = {math.log(2):.4f}、β = {BETA}、{NUM_PAIRS} 組")
    policy.eval()
    l, dc, dr = measure(policy, sft, enc, 0)
    print(f"[eval ] loss {l:.4f}  Δlogπ(chosen) {dc:+.2f}  Δlogπ(rejected) {dr:+.2f}")
    policy.train()
    for k in range(NUM_REPEATS):
        l, dc, dr = measure(policy, sft, enc, k)
        print(f"[train] 乱数{k} loss {l:.4f}  Δlogπ(chosen) {dc:+.2f}  Δlogπ(rejected) {dr:+.2f}")


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """測定を実行する。"""
    check_phase()
    visualize()


if __name__ == "__main__":
    main()
