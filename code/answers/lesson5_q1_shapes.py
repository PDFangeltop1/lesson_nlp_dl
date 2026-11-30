"""第5回 基礎1:Self-Attention の各テンソルの形を確かめる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson5_q1_shapes.py
※ 学習するパラメータがないので train_phase は省略し、check_phase と visualize だけにしている。
"""
import math
import torch, torch.nn as nn

# ==================== 設定 ====================
SEED    = 0    # 乱数のシード
SEQ_LEN = 5    # 系列の長さ n
D_MODEL = 64   # 埋め込みの次元 d
D_K     = 16   # Q・K の次元
D_V     = 16   # V の次元
BATCH   = 32   # バッチサイズ B

# ==================== 各フェーズ ====================
def check_phase():
    """バッチなし・バッチありの両方で、各テンソルの形を記録する"""
    torch.manual_seed(SEED)
    Wq, Wk = nn.Linear(D_MODEL, D_K, bias=False), nn.Linear(D_MODEL, D_K, bias=False)
    Wv, Wo = nn.Linear(D_MODEL, D_V, bias=False), nn.Linear(D_V, D_MODEL, bias=False)
    shapes = {}
    for name, X in [("バッチなし", torch.randn(SEQ_LEN, D_MODEL)),
                    (f"B={BATCH}", torch.randn(BATCH, SEQ_LEN, D_MODEL))]:
        Q, K, V = Wq(X), Wk(X), Wv(X)
        S = Q @ K.transpose(-2, -1) / math.sqrt(D_K)
        O = S.softmax(-1) @ V
        shapes[name] = {"X": X.shape, "Q": Q.shape, "K": K.shape, "V": V.shape,
                        "QK^T": S.shape, "O = AV": O.shape, "O W_O": Wo(O).shape}
    return shapes

def visualize(shapes):
    for name, d in shapes.items():
        print(f"[{name}]")
        for k, v in d.items():
            print(f"  {k:<7} {tuple(v)}")

# ==================== 実行 ====================
def main():
    visualize(check_phase())

if __name__ == "__main__":
    main()
