"""第8回 基礎3:d=4096 のとき、GELU の FFN と SwiGLU の FFN の重みの数を比べる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q3_swiglu_params.py
"""
import torch.nn as nn

# ==================== 設定 ====================
D_MODEL = 4096          # モデルの次元(Llama 1 の 7B と同じ)
GELU_RATIO = 4          # GELU の FFN の中間の倍率
SWIGLU_HIDDEN = 11008   # Llama 1 7B の SwiGLU の中間の次元(8d/3 を 256 の倍数に切り上げ)
MULTIPLE_OF = 256       # 切り上げの単位

def gelu_ffn(d):
    """W1(d→4d) と W2(4d→d) の2つの行列"""
    return nn.Sequential(nn.Linear(d, GELU_RATIO * d, bias=False), nn.GELU(),
                         nn.Linear(GELU_RATIO * d, d, bias=False))

def swiglu_ffn(d, h):
    """W_gate(d→h)、W_up(d→h)、W_down(h→d) の3つの行列"""
    return nn.ModuleList([nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False),
                          nn.Linear(h, d, bias=False)])

def count(m):
    return sum(p.numel() for p in m.parameters())

def check_phase():
    """11008 が 8d/3 の切り上げになっているか、実際の数が式と一致するかを確かめる"""
    h = -(-(8 * D_MODEL // 3) // MULTIPLE_OF) * MULTIPLE_OF
    print(f"8d/3 = {8 * D_MODEL / 3:.2f} → {MULTIPLE_OF} の倍数に切り上げ = {h}(期待値 {SWIGLU_HIDDEN})")
    assert count(gelu_ffn(D_MODEL)) == 2 * GELU_RATIO * D_MODEL ** 2
    assert count(swiglu_ffn(D_MODEL, SWIGLU_HIDDEN)) == 3 * D_MODEL * SWIGLU_HIDDEN
    print("式とモデルの数が一致")

def visualize():
    g = count(gelu_ffn(D_MODEL))
    s = count(swiglu_ffn(D_MODEL, SWIGLU_HIDDEN))
    exact = 3 * D_MODEL * (8 * D_MODEL / 3)
    print(f"GELU   (2 × d × 4d)         : {g:>13,}")
    print(f"SwiGLU (3 × d × 11008)      : {s:>13,}  (GELU の {s / g:.4f} 倍)")
    print(f"SwiGLU (3 × d × 8d/3、切り上げなし): {exact:>13,.0f}")

def main():
    check_phase()
    visualize()

if __name__ == "__main__":
    main()
