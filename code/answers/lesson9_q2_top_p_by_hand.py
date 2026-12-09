"""第9回 基礎2:top-p と top-k を手計算の例で確かめ、cumsum >= p で捨てる誤った実装と比べる。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
from lesson9_decoding import top_k_filter, top_p_filter  # noqa: E402  講義の実装をそのまま使う

TOKENS = ["A", "B", "C", "D", "E"]                 # トークン名
PROBS_AB = [0.50, 0.25, 0.15, 0.06, 0.04]          # (a)(b) の確率
PROBS_C = [0.95, 0.02, 0.015, 0.01, 0.005]         # (c) の確率(1位が 0.95。残りは合計 0.05 になる適当な値)
P_A = 0.8                                          # (a) の p
K_B = 2                                            # (b) の k
P_C = 0.9                                          # (c) の p
TOL = 1e-6                                         # 確率の比較の許容誤差


def top_p_filter_buggy(logits: torch.Tensor, p: float) -> torch.Tensor:
    """誤った実装:累積確率(自分を含む)が p 以上の位置を捨てる。"""
    probs = F.softmax(logits, dim=-1)
    sorted_p, order = probs.sort(dim=-1, descending=True)
    remove_sorted = sorted_p.cumsum(dim=-1) >= p
    remove = remove_sorted.scatter(-1, order, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


def kept(filtered: torch.Tensor) -> dict:
    """残ったトークンと、正規化した確率を返す(全部消えたら nan になる)。"""
    p = F.softmax(filtered, dim=-1)
    return {t: round(x, 3) for t, x in zip(TOKENS, p.tolist()) if not (x == 0.0)}


def check_phase() -> None:
    """手計算の答えと一致するかを確かめる。"""
    la, lc = torch.tensor(PROBS_AB).log(), torch.tensor(PROBS_C).log()
    a = F.softmax(top_p_filter(la, P_A), -1)
    assert torch.allclose(a[:3], torch.tensor([0.5, 0.25, 0.15]) / 0.9, atol=TOL) and a[3:].sum() < TOL
    b = F.softmax(top_k_filter(la, K_B), -1)
    assert torch.allclose(b[:2], torch.tensor([0.5, 0.25]) / 0.75, atol=TOL)
    c = top_p_filter(lc, P_C)
    assert (c > float("-inf")).sum().item() == 1
    print("[確認] OK:(a)(b)(c) が手計算と一致")


def visualize() -> None:
    """正しい実装と誤った実装で、残るトークンを並べて表示する。"""
    la, lc = torch.tensor(PROBS_AB).log(), torch.tensor(PROBS_C).log()
    print(f"(a) top-p {P_A}         : {kept(top_p_filter(la, P_A))}")
    print(f"(b) top-k {K_B}           : {kept(top_k_filter(la, K_B))}")
    print(f"(c) top-p {P_C}(正しい): {kept(top_p_filter(lc, P_C))}")
    print(f"(c) top-p {P_C}(誤り)  : {kept(top_p_filter_buggy(lc, P_C))}  ← 全部消えて nan")
    print(f"(a) top-p {P_A}(誤り)  : {kept(top_p_filter_buggy(la, P_A))}  ← p をまたぐ C が消える")


def main() -> None:
    check_phase()
    visualize()


if __name__ == "__main__":
    main()
