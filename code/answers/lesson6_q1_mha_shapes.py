"""第6回 基礎1:Multi-head Attention の各テンソルの形を確かめる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson6_q1_mha_shapes.py
※ 学習するパラメータがないので train_phase は省略し、check_phase と visualize だけにしている。
"""
import math
import torch, torch.nn as nn

# ==================== 設定 ====================
SEED      = 0     # 乱数のシード
BATCH     = 16    # バッチサイズ B
SEQ_LEN   = 100   # 系列の長さ n
D_MODEL   = 512   # 次元 d
NUM_HEADS = 8     # ヘッド数 h

# ==================== 各フェーズ ====================
def check_phase():
    torch.manual_seed(SEED)
    B, n, d, h = BATCH, SEQ_LEN, D_MODEL, NUM_HEADS
    dk = d // h
    x = torch.randn(B, n, d)
    Wq, Wk, Wv, Wo = (nn.Linear(d, d) for _ in range(4))
    split = lambda t: t.view(B, n, h, dk).transpose(1, 2)
    Q, K, V = split(Wq(x)), split(Wk(x)), split(Wv(x))
    S = Q @ K.transpose(-2, -1) / math.sqrt(dk)
    O = (S.softmax(-1) @ V)
    concat = O.transpose(1, 2).reshape(B, n, d)
    return {"(a) d_k": dk, "(b) Q": tuple(Q.shape), "(c) S": tuple(S.shape),
            "ヘッドごとの出力 A@V": tuple(O.shape), "(d) 結合後": tuple(concat.shape),
            "W_O の後": tuple(Wo(concat).shape)}

def visualize(r):
    for k, v in r.items():
        print(f"{k:<20} {v}")

# ==================== 実行 ====================
def main():
    visualize(check_phase())

if __name__ == "__main__":
    main()
