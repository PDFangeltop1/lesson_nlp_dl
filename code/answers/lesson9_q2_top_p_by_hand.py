"""第9回 基礎2:top-p と top-k を手計算の例で確かめ、cumsum >= p で捨てる誤った実装と比べる。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson9_q2_top_p_by_hand.py --config dir_lesson_nlp_dl/configs/lesson9_answers/q2/top_p_by_hand.yaml
結果は data/lesson9_answers_results/q2/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402
from common.cfg.decoding import top_k_filter, top_p_filter  # noqa: E402  第9回の部品



def top_p_filter_buggy(logits: torch.Tensor, p: float) -> torch.Tensor:
    """誤った実装:累積確率(自分を含む)が p 以上の位置を捨てる。"""
    probs = F.softmax(logits, dim=-1)
    sorted_p, order = probs.sort(dim=-1, descending=True)
    remove_sorted = sorted_p.cumsum(dim=-1) >= p
    remove = remove_sorted.scatter(-1, order, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


def kept(filtered: torch.Tensor, tokens) -> dict:
    """残ったトークンと、正規化した確率を返す(全部消えたら nan になる)。"""
    p = F.softmax(filtered, dim=-1)
    return {t: round(x, 3) for t, x in zip(tokens, p.tolist()) if not (x == 0.0)}


def check_phase(cfg) -> None:
    """手計算の答えと一致するかを確かめる。"""
    P_A, K_B, P_C, TOL = cfg.p_a, cfg.k_b, cfg.p_c, cfg.tol
    la, lc = torch.tensor(cfg.probs_ab).log(), torch.tensor(cfg.probs_c).log()
    a = F.softmax(top_p_filter(la, P_A), -1)
    assert torch.allclose(a[:3], torch.tensor([0.5, 0.25, 0.15]) / 0.9, atol=TOL) and a[3:].sum() < TOL
    b = F.softmax(top_k_filter(la, K_B), -1)
    assert torch.allclose(b[:2], torch.tensor([0.5, 0.25]) / 0.75, atol=TOL)
    c = top_p_filter(lc, P_C)
    assert (c > float("-inf")).sum().item() == 1
    print("[確認] OK:(a)(b)(c) が手計算と一致")


def visualize(cfg) -> dict:
    """正しい実装と誤った実装で、残るトークンを並べて表示する。"""
    P_A, K_B, P_C, tk = cfg.p_a, cfg.k_b, cfg.p_c, cfg.tokens
    la, lc = torch.tensor(cfg.probs_ab).log(), torch.tensor(cfg.probs_c).log()
    out = {"a": kept(top_p_filter(la, P_A), tk), "b": kept(top_k_filter(la, K_B), tk),
           "c": kept(top_p_filter(lc, P_C), tk), "c_buggy": kept(top_p_filter_buggy(lc, P_C), tk),
           "a_buggy": kept(top_p_filter_buggy(la, P_A), tk)}
    print(f"(a) top-p {P_A}         : {out['a']}")
    print(f"(b) top-k {K_B}           : {out['b']}")
    print(f"(c) top-p {P_C}(正しい): {out['c']}")
    print(f"(c) top-p {P_C}(誤り)  : {out['c_buggy']}  ← 全部消えて nan")
    print(f"(a) top-p {P_A}(誤り)  : {out['a_buggy']}  ← p をまたぐ C が消える")
    return {k: {kk: (None if vv != vv else vv) for kk, vv in v.items()} for k, v in out.items()}   # nan は JSON で null にする


def main() -> None:
    """YAML の例で確認し、残るトークンを表示して保存する"""
    cfg, run_dir = setup()
    check_phase(cfg)
    save_result(run_dir, visualize(cfg))


if __name__ == "__main__":
    main()
