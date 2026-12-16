"""第11回 応用5:SFT モデルの「好みの正解率」が低いのは、回答の長さのせいかを確かめる。

好みの組を「rejected が chosen より短い組」と「長い組」に分け、
  合計の log π で比べた好みの正解率(講義と同じ)
  文字あたりの平均 log π で比べた好みの正解率(長さの効果を除いたもの)
を比べる。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402
import lesson10_sft as s  # noqa: E402
import lesson11_rlhf_dpo as L  # noqa: E402

# ==================== 設定 ====================
EVAL_N = L.EVAL_N          # 講義と同じく、train は先頭 60 組、held は 60 組
NUM_SHOW = 3               # 合計では負けるが平均では勝つ組を表示する数
SHOW_CHARS = 30            # 例を表示する文字数


@torch.no_grad()
def scores(model, pairs: list, stoi: dict) -> dict:
    """各組の chosen・rejected の 合計 log π、文字数を返す。"""
    xc, yc, xr, yr = L.encode_pairs(pairs, stoi)
    return {"sum_c": L.seq_logprob(model, xc, yc), "sum_r": L.seq_logprob(model, xr, yr),
            "len_c": (yc != s.IGNORE).sum(-1).float(), "len_r": (yr != s.IGNORE).sum(-1).float()}


def rate(mask: torch.Tensor, win: torch.Tensor) -> str:
    """mask の組のうち win の割合を「k/n (p%)」で返す。"""
    n = int(mask.sum())
    k = int((win & mask).sum())
    return f"{k:>2}/{n:<2} ({k / n:.0%})" if n else "  -  "


def check_phase() -> None:
    """長さで分けて、合計と平均の好みの正解率を比べる。"""
    base, vocab, _ = g.load_model()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, _, _ = g.build_data()
    data = s.build_sft_data(LOG_FLAG=False)
    sft = L.get_sft_model(base, data, stoi, pre_train)
    torch.manual_seed(L.SEED)
    pref = L.build_pref_data(sft, data, stoi, vocab)
    for key in ["train", "held"]:
        pairs = pref[key][:EVAL_N]
        sc = scores(sft, pairs, stoi)
        win_sum = sc["sum_c"] > sc["sum_r"]
        win_avg = sc["sum_c"] / sc["len_c"] > sc["sum_r"] / sc["len_r"]
        short = sc["len_r"] < sc["len_c"]
        all_ = torch.ones_like(short)
        print(f"\n=== {key}({len(pairs)} 組)  文字数の平均 chosen {sc['len_c'].mean():.1f}、rejected {sc['len_r'].mean():.1f} ===")
        print(f"{'':<22}{'合計 log π で比較':>18}{'平均 log π で比較':>18}")
        for name, m in [("rejected の方が短い", short), ("rejected の方が長いか同じ", ~short), ("全体", all_)]:
            print(f"{name:<22}{rate(m, win_sum):>18}{rate(m, win_avg):>18}")
        flip = (~win_sum & win_avg).nonzero().flatten().tolist()
        print(f"合計では負け、平均では勝つ組:{len(flip)} 組(うち {min(NUM_SHOW, len(flip))} 組を表示)")
        for i in flip[:NUM_SHOW]:
            head, _, c, r = pairs[i]
            print(f"  {head}  chosen {int(sc['len_c'][i])}文字 合計 {sc['sum_c'][i]:.1f} 平均 {sc['sum_c'][i] / sc['len_c'][i]:.3f}"
                  f" / rejected {int(sc['len_r'][i])}文字 合計 {sc['sum_r'][i]:.1f} 平均 {sc['sum_r'][i] / sc['len_r'][i]:.3f}")
            print(f"     chosen  : {c.strip()[:SHOW_CHARS]}\n     rejected: {r.strip()[:SHOW_CHARS]}")


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """実験を実行する。"""
    check_phase()
    visualize()


if __name__ == "__main__":
    main()
