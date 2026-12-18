"""第8回 基礎3:d=4096 のとき、GELU の FFN と SwiGLU の FFN の重みの数を比べる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q3_swiglu_params.py --config dir_lesson_nlp_dl/configs/lesson8_answers/q3/llama7b.yaml
結果は data/lesson8_answers_results/q3/<YAML の名前>/ に保存する。
"""
import logging
import sys
from pathlib import Path

import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第7回のファイルと同じログの形


def gelu_ffn(d, ratio):
    """W1(d→ratio·d) と W2(ratio·d→d) の2つの行列"""
    return nn.Sequential(nn.Linear(d, ratio * d, bias=False), nn.GELU(),
                         nn.Linear(ratio * d, d, bias=False))


def swiglu_ffn(d, h):
    """W_gate(d→h)、W_up(d→h)、W_down(h→d) の3つの行列"""
    return nn.ModuleList([nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False),
                          nn.Linear(h, d, bias=False)])


def count(m):
    """パラメータ数を数える"""
    return sum(p.numel() for p in m.parameters())


def check_phase(cfg):
    """swiglu_hidden が 8d/3 の切り上げになっているか、実際の数が式と一致するかを確かめる"""
    d, mult = cfg.d_model, cfg.multiple_of
    h = -(-(8 * d // 3) // mult) * mult
    print(f"8d/3 = {8 * d / 3:.2f} → {mult} の倍数に切り上げ = {h}(期待値 {cfg.swiglu_hidden})")
    assert count(gelu_ffn(d, cfg.gelu_ratio)) == 2 * cfg.gelu_ratio * d ** 2
    assert count(swiglu_ffn(d, cfg.swiglu_hidden)) == 3 * d * cfg.swiglu_hidden
    print("式とモデルの数が一致")


def visualize(cfg) -> dict:
    """GELU と SwiGLU の重みの数を表示し、結果を返す"""
    d = cfg.d_model
    g = count(gelu_ffn(d, cfg.gelu_ratio))
    s = count(swiglu_ffn(d, cfg.swiglu_hidden))
    exact = 3 * d * (8 * d / 3)
    print(f"GELU   (2 × d × 4d)         : {g:>13,}")
    print(f"SwiGLU (3 × d × {cfg.swiglu_hidden})      : {s:>13,}  (GELU の {s / g:.4f} 倍)")
    print(f"SwiGLU (3 × d × 8d/3、切り上げなし): {exact:>13,.0f}")
    return {"gelu": g, "swiglu": s, "swiglu_exact": exact}


def main():
    """確認と表示を実行し、結果を保存する。"""
    cfg, run_dir = setup()
    check_phase(cfg)
    save_result(run_dir, visualize(cfg))


if __name__ == "__main__":
    main()
