"""第9回 基礎1:温度 T → 0 で、温度つきの分布が greedy(argmax)に近づくことを数値で確かめる。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson9_q1_temperature_limit.py --config dir_lesson_nlp_dl/configs/lesson9_answers/q1/temperature_limit.yaml
結果は data/lesson9_answers_results/q1/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402



def naive_softmax(logits: torch.Tensor, t: float) -> torch.Tensor:
    """exp(l_i/T) / Σ exp(l_j/T) を、そのまま計算する(T が小さいとあふれる)。"""
    e = torch.exp(logits / t)
    return e / e.sum()


def stable_softmax(logits: torch.Tensor, t: float) -> torch.Tensor:
    """分子と分母を exp(l_max/T) で割った形で計算する(証明と同じ変形)。"""
    return F.softmax(logits / t, dim=-1)


def check_phase(logits: torch.Tensor, cfg) -> None:
    """T がとても小さいとき、素朴な式は nan になり、変形した式は one-hot になることを確かめる。"""
    TINY_T, TOL = cfg.tiny_t, cfg.tol
    naive = naive_softmax(logits, TINY_T)
    stable = stable_softmax(logits, TINY_T)
    onehot = F.one_hot(logits.argmax(), len(logits)).float()
    print(f"[確認] T={TINY_T}:素朴な式 {naive.tolist()}(exp があふれて inf/inf = nan)")
    print(f"[確認] T={TINY_T}:変形した式 {[round(x, 6) for x in stable.tolist()]}")
    assert torch.isnan(naive).any(), "素朴な式があふれていない"
    assert (stable - onehot).abs().max() < TOL, "変形した式が one-hot になっていない"
    print("[確認] OK:変形した式は argmax の one-hot に一致")


def visualize(logits: torch.Tensor, cfg) -> dict:
    """温度ごとに、各トークンの確率を表で示す。"""
    rows = {}
    gap = (logits.max() - logits.sort(descending=True).values[1]).item()
    print(f"\nロジット {list(cfg.logits)}(1位と2位の差 Δ = {gap:g})")
    print(f"{'T':>6}" + "".join(f"{f'p(l={l:g})':>12}" for l in logits.tolist()) + f"{'2位/1位 = e^(-Δ/T)':>22}")
    for t in cfg.temperatures:
        p = stable_softmax(logits, t)
        rows[t] = p.tolist()
        print(f"{t:>6}" + "".join(f"{x:>12.6f}" for x in p.tolist()) + f"{(p[1] / p[0]).item():>22.2e}")
    return rows


def main() -> None:
    """YAML のロジットで確認し、温度ごとの確率を表にして保存する"""
    cfg, run_dir = setup()
    logits = torch.tensor(cfg.logits)
    check_phase(logits, cfg)
    save_result(run_dir, {"probs": visualize(logits, cfg)})


if __name__ == "__main__":
    main()
