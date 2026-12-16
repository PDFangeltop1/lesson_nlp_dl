"""第11回 基礎1・3:Bradley-Terry の損失と勾配、DPO の損失を計算する(autograd で勾配も確かめる)。"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# ==================== 設定 ====================
R_W, R_L = 1.5, 0.5          # 基礎1:chosen と rejected の報酬
SHIFT = 10.0                 # 基礎1(b):全員に足す定数
DLOGP_W, DLOGP_L = -2.0, -6.0  # 基礎3:log π − log π_ref(chosen、rejected)
BETAS = [0.1, 0.5]           # 基礎3:比べる β


def bt_loss(r_w: torch.Tensor, r_l: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry の損失 -log σ(r_w - r_l)。"""
    return -F.logsigmoid(r_w - r_l)


def check_phase() -> None:
    """基礎1 (a)(b)(c) と基礎3 (a) を計算する。"""
    r_w = torch.tensor(R_W, requires_grad=True)
    r_l = torch.tensor(R_L, requires_grad=True)
    loss = bt_loss(r_w, r_l)
    loss.backward()
    print(f"[基礎1(a)] 損失 = {loss.item():.4f}(式 log(1+e^-1) = {math.log(1 + math.exp(-1)):.4f})")
    shifted = bt_loss(torch.tensor(R_W + SHIFT), torch.tensor(R_L + SHIFT)).item()
    print(f"[基礎1(b)] 全員に {SHIFT} を足した損失 = {shifted:.4f}(変わらない)")
    print(f"[基礎1(c)] ∂L/∂r_w = {r_w.grad.item():+.4f}、∂L/∂r_l = {r_l.grad.item():+.4f}"
          f"(式 -σ(-1) = {-1 / (1 + math.e):+.4f})")
    for beta in BETAS:
        m = beta * (DLOGP_W - DLOGP_L)
        l = -F.logsigmoid(torch.tensor(m)).item()
        print(f"[基礎3(a)] β={beta}: 差 {m:.1f}、σ = {torch.sigmoid(torch.tensor(m)).item():.3f}、損失 = {l:.4f}")
    print(f"[基礎3(b)] 参考:差が 0 のときの損失 ln 2 = {math.log(2):.4f}")


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """計算を実行する。"""
    check_phase()
    visualize()


if __name__ == "__main__":
    main()
