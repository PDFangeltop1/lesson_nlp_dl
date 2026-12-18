"""第11回 基礎1・3:Bradley-Terry の損失と勾配、DPO の損失を計算する(autograd で勾配も確かめる)。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q1_q3_bt_dpo.py --config dir_lesson_nlp_dl/configs/lesson11_answers/q1_q3/bt_dpo.yaml
結果は data/lesson11_answers_results/q1_q3/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402



def bt_loss(r_w: torch.Tensor, r_l: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry の損失 -log σ(r_w - r_l)。"""
    return -F.logsigmoid(r_w - r_l)


def check_phase(cfg) -> dict:
    """基礎1 (a)(b)(c) と基礎3 (a) を計算する。"""
    R_W, R_L, SHIFT, DLOGP_W, DLOGP_L = cfg.r_w, cfg.r_l, cfg.shift, cfg.dlogp_w, cfg.dlogp_l
    out = {"q3": {}}
    r_w = torch.tensor(R_W, requires_grad=True)
    r_l = torch.tensor(R_L, requires_grad=True)
    loss = bt_loss(r_w, r_l)
    loss.backward()
    print(f"[基礎1(a)] 損失 = {loss.item():.4f}(式 log(1+e^-1) = {math.log(1 + math.exp(-1)):.4f})")
    shifted = bt_loss(torch.tensor(R_W + SHIFT), torch.tensor(R_L + SHIFT)).item()
    print(f"[基礎1(b)] 全員に {SHIFT} を足した損失 = {shifted:.4f}(変わらない)")
    print(f"[基礎1(c)] ∂L/∂r_w = {r_w.grad.item():+.4f}、∂L/∂r_l = {r_l.grad.item():+.4f}"
          f"(式 -σ(-1) = {-1 / (1 + math.e):+.4f})")
    out.update(loss=loss.item(), shifted=shifted, grad_w=r_w.grad.item(), grad_l=r_l.grad.item())
    for beta in cfg.betas:
        m = beta * (DLOGP_W - DLOGP_L)
        l = -F.logsigmoid(torch.tensor(m)).item()
        out["q3"][str(beta)] = l
        print(f"[基礎3(a)] β={beta}: 差 {m:.1f}、σ = {torch.sigmoid(torch.tensor(m)).item():.3f}、損失 = {l:.4f}")
    print(f"[基礎3(b)] 参考:差が 0 のときの損失 ln 2 = {math.log(2):.4f}")
    return out


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """計算を実行して保存する。"""
    cfg, run_dir = setup()
    save_result(run_dir, check_phase(cfg))
    visualize()


if __name__ == "__main__":
    main()
