"""第5回 導出3:位置なし・マスクなしの Self-Attention を何層重ねても、出力の平均は語順で変わらない
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson5_q3_invariance.py
※ 学習するパラメータがないので train_phase は省略し、check_phase と visualize だけにしている。
"""
import math
import torch

# ==================== 設定 ====================
SEED       = 0     # 乱数のシード
SEQ_LEN    = 6     # 系列の長さ
D_MODEL    = 16    # 次元
NUM_LAYERS = 8     # 重ねる層の数
ATOL       = 1e-5  # 一致とみなす誤差

# ==================== モデル ====================
def make_layers():
    g = lambda: torch.randn(D_MODEL, D_MODEL) / math.sqrt(D_MODEL)
    return [(g(), g(), g()) for _ in range(NUM_LAYERS)]

def forward(X, layers, causal=False, pos=None):
    """各層:X ← X + softmax(QK^T/√d) V"""
    if pos is not None:
        X = X + pos
    n = X.size(0)
    for Wq, Wk, Wv in layers:
        S = (X @ Wq) @ (X @ Wk).T / math.sqrt(D_MODEL)
        if causal:
            S = S.masked_fill(~torch.tril(torch.ones(n, n, dtype=torch.bool)), float("-inf"))
        X = X + S.softmax(-1) @ (X @ Wv)
    return X

# ==================== 各フェーズ ====================
def check_phase():
    torch.manual_seed(SEED)
    layers = make_layers()
    X = torch.randn(SEQ_LEN, D_MODEL)
    pos = torch.randn(SEQ_LEN, D_MODEL)
    perm = torch.randperm(SEQ_LEN)
    r = {"perm": perm.tolist()}
    for name, kw in [("位置なし・マスクなし", {}),
                     ("位置なし・因果マスク", {"causal": True}),
                     ("位置埋め込み・マスクなし", {"pos": pos})]:
        out, out_p = forward(X, layers, **kw), forward(X[perm], layers, **kw)
        r[name] = {
            "同変 (出力も同じ順に並び替わるだけ)": torch.allclose(out[perm], out_p, atol=ATOL),
            "平均が不変": torch.allclose(out.mean(0), out_p.mean(0), atol=ATOL),
        }
    return r

def visualize(r):
    print(f"{NUM_LAYERS} 層、語順を {r.pop('perm')} に入れ替えた")
    for name, d in r.items():
        print(f"  {name}: " + "  ".join(f"{k}={v}" for k, v in d.items()))

# ==================== 実行 ====================
def main():
    visualize(check_phase())

if __name__ == "__main__":
    main()
