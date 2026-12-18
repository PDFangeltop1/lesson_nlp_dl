"""第11回 応用5:SFT モデルの「好みの正解率」が低いのは、回答の長さのせいかを確かめる。

好みの組を「rejected が chosen より短い組」と「長い組」に分け、
  合計の log π で比べた好みの正解率(講義と同じ)
  文字あたりの平均 log π で比べた好みの正解率(長さの効果を除いたもの)
を比べる。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q5_length_bias.py --config dir_lesson_nlp_dl/configs/lesson11_answers/q5/length_bias.yaml
結果は data/lesson11_answers_results/q5/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402
import lesson11_rlhf_dpo as L  # noqa: E402
from common.cfg.legal_sft import IGNORE  # noqa: E402  第10回の部品
from common.cfg.preference import encode_pairs, seq_logprob  # noqa: E402  第11回の部品



@torch.no_grad()
def scores(model, pairs: list, stoi: dict, cfg) -> dict:
    """各組の chosen・rejected の 合計 log π、文字数を返す。"""
    xc, yc, xr, yr = encode_pairs(pairs, stoi, cfg)
    return {"sum_c": seq_logprob(model, xc, yc), "sum_r": seq_logprob(model, xr, yr),
            "len_c": (yc != IGNORE).sum(-1).float(), "len_r": (yr != IGNORE).sum(-1).float()}


def rate(mask: torch.Tensor, win: torch.Tensor) -> str:
    """mask の組のうち win の割合を「k/n (p%)」で返す。"""
    n = int(mask.sum())
    k = int((win & mask).sum())
    return f"{k:>2}/{n:<2} ({k / n:.0%})" if n else "  -  "


def check_phase(cfg) -> dict:
    """長さで分けて、合計と平均の好みの正解率を比べる。"""
    EVAL_N, NUM_SHOW, SHOW_CHARS = cfg.eval.n, cfg.q_num_show, cfg.q_show_chars   # 講義と同じく、train は先頭 60 組、held は 60 組
    _, _, stoi, _, _, sft, pref = L.prepare(cfg)        # 講義と同じ SFT モデルと好みのデータ
    out = {}
    for key in ["train", "held"]:
        pairs = pref[key][:EVAL_N]
        sc = scores(sft, pairs, stoi, cfg)
        win_sum = sc["sum_c"] > sc["sum_r"]
        win_avg = sc["sum_c"] / sc["len_c"] > sc["sum_r"] / sc["len_r"]
        short = sc["len_r"] < sc["len_c"]
        all_ = torch.ones_like(short)
        print(f"\n=== {key}({len(pairs)} 組)  文字数の平均 chosen {sc['len_c'].mean():.1f}、rejected {sc['len_r'].mean():.1f} ===")
        print(f"{'':<22}{'合計 log π で比較':>18}{'平均 log π で比較':>18}")
        for name, m in [("rejected の方が短い", short), ("rejected の方が長いか同じ", ~short), ("全体", all_)]:
            print(f"{name:<22}{rate(m, win_sum):>18}{rate(m, win_avg):>18}")
        flip = (~win_sum & win_avg).nonzero().flatten().tolist()
        out[key] = {"win_sum": win_sum.float().mean().item(), "win_avg": win_avg.float().mean().item(), "n_flip": len(flip)}
        print(f"合計では負け、平均では勝つ組:{len(flip)} 組(うち {min(NUM_SHOW, len(flip))} 組を表示)")
        for i in flip[:NUM_SHOW]:
            head, _, c, r = pairs[i]
            print(f"  {head}  chosen {int(sc['len_c'][i])}文字 合計 {sc['sum_c'][i]:.1f} 平均 {sc['sum_c'][i] / sc['len_c'][i]:.3f}"
                  f" / rejected {int(sc['len_r'][i])}文字 合計 {sc['sum_r'][i]:.1f} 平均 {sc['sum_r'][i] / sc['len_r'][i]:.3f}")
            print(f"     chosen  : {c.strip()[:SHOW_CHARS]}\n     rejected: {r.strip()[:SHOW_CHARS]}")
    return out


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """実験を実行して保存する。"""
    cfg, run_dir = setup()
    save_result(run_dir, check_phase(cfg))
    visualize()


if __name__ == "__main__":
    main()
