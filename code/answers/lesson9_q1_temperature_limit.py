"""第9回 基礎1:温度 T → 0 で、温度つきの分布が greedy(argmax)に近づくことを数値で確かめる。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

LOGITS = [2.0, 1.5, 0.3, -1.0]          # 例のロジット(1位=2.0、2位=1.5、同点なし)
TEMPERATURES = [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01]   # 試す温度(だんだん 0 に近づける)
TINY_T = 0.001                          # 「ほぼ 0」とみなす温度(素朴な式があふれるのを見せる)
TOL = 1e-6                              # 「ほぼ one-hot」とみなす誤差


def naive_softmax(logits: torch.Tensor, t: float) -> torch.Tensor:
    """exp(l_i/T) / Σ exp(l_j/T) を、そのまま計算する(T が小さいとあふれる)。"""
    e = torch.exp(logits / t)
    return e / e.sum()


def stable_softmax(logits: torch.Tensor, t: float) -> torch.Tensor:
    """分子と分母を exp(l_max/T) で割った形で計算する(証明と同じ変形)。"""
    return F.softmax(logits / t, dim=-1)


def check_phase(logits: torch.Tensor) -> None:
    """T がとても小さいとき、素朴な式は nan になり、変形した式は one-hot になることを確かめる。"""
    naive = naive_softmax(logits, TINY_T)
    stable = stable_softmax(logits, TINY_T)
    onehot = F.one_hot(logits.argmax(), len(logits)).float()
    print(f"[確認] T={TINY_T}:素朴な式 {naive.tolist()}(exp があふれて inf/inf = nan)")
    print(f"[確認] T={TINY_T}:変形した式 {[round(x, 6) for x in stable.tolist()]}")
    assert torch.isnan(naive).any(), "素朴な式があふれていない"
    assert (stable - onehot).abs().max() < TOL, "変形した式が one-hot になっていない"
    print("[確認] OK:変形した式は argmax の one-hot に一致")


def visualize(logits: torch.Tensor) -> None:
    """温度ごとに、各トークンの確率を表で示す。"""
    gap = (logits.max() - logits.sort(descending=True).values[1]).item()
    print(f"\nロジット {LOGITS}(1位と2位の差 Δ = {gap:g})")
    print(f"{'T':>6}" + "".join(f"{f'p(l={l:g})':>12}" for l in logits.tolist()) + f"{'2位/1位 = e^(-Δ/T)':>22}")
    for t in TEMPERATURES:
        p = stable_softmax(logits, t)
        print(f"{t:>6}" + "".join(f"{x:>12.6f}" for x in p.tolist()) + f"{(p[1] / p[0]).item():>22.2e}")


def main() -> None:
    logits = torch.tensor(LOGITS)
    check_phase(logits)
    visualize(logits)


if __name__ == "__main__":
    main()
