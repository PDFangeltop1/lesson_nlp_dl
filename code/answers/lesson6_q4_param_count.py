"""第6回 導出4:GPT 型モデル(L=24, d=1024, V=32000)のパラメータ数を、式と実際のモデルで比べる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson6_q4_param_count.py
モデルは meta デバイス上に作る(形だけでメモリを使わない)。
※ 学習しないので train_phase は省略し、check_phase と visualize だけにしている。
"""
import sys, torch, torch.nn as nn
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
from lesson6_components import Block

# ==================== 設定 ====================
NUM_LAYERS = 24       # 層の数 L
D_MODEL    = 1024     # 次元 d
VOCAB      = 32_000   # 語彙数 V
NUM_HEADS  = 16       # ヘッド数(パラメータ数には影響しない)
FFN_MULT   = 4        # d_ff = 4d
M          = 10 ** 6  # 百万

# ==================== 各フェーズ ====================
def check_phase():
    L, d, V = NUM_LAYERS, D_MODEL, VOCAB
    formula = {"FFN": 8 * d * d * L, "Attention": 4 * d * d * L, "埋め込み": V * d}
    with torch.device("meta"):
        blocks = nn.ModuleList(Block(d, NUM_HEADS, FFN_MULT) for _ in range(L))
        emb = nn.Embedding(V, d)            # 出力層と共有するので1回だけ数える
    count = lambda mods: sum(p.numel() for m in mods for p in m.parameters())
    actual = {
        "FFN": count([b.ffn for b in blocks]),
        "Attention": count([b.attn for b in blocks]),
        "LayerNorm": count([m for b in blocks for m in (b.ln1, b.ln2)]),
        "埋め込み": count([emb]),
    }
    return formula, actual

def visualize(result):
    formula, actual = result
    ft, at = sum(formula.values()), sum(actual.values())
    print(f"{'部品':<10}{'式(百万)':>10}{'割合':>8}{'実際(百万)':>12}{'割合':>8}")
    for k in actual:
        f = formula.get(k)
        fs = f"{f/M:10.2f}{f/ft:8.1%}" if f else f"{'-':>10}{'-':>8}"
        print(f"{k:<10}{fs}{actual[k]/M:12.2f}{actual[k]/at:8.1%}")
    print(f"{'合計':<10}{ft/M:10.2f}{'':>8}{at/M:12.2f}")

# ==================== 実行 ====================
def main():
    visualize(check_phase())

if __name__ == "__main__":
    main()
