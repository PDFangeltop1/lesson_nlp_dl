"""第4回 導出3:Attention の重みがすべて等しい(α=1/S)とき、文脈ベクトルは何になるか
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson4_q3_uniform_attention.py
※ 学習するパラメータがないので train_phase は省略し、確認(check_phase)と表示(visualize)だけにしている。
"""
import torch

# ==================== 設定 ====================
SEED       = 0     # 乱数のシード
HIDDEN_DIM = 8     # エンコーダの隠れ状態の次元
WORDS = ["売主", "は", "目的物", "を", "引き渡す"]   # 入力文(各単語に隠れ状態を1つ割り当てる)
NUM_DIMS_TO_SHOW = 4   # 表示するベクトルの次元数

# ==================== データ ====================
def build_data():
    """各単語の隠れ状態 H (S, h) を作る(ここでは乱数で代用)"""
    torch.manual_seed(SEED)
    return torch.randn(len(WORDS), HIDDEN_DIM)

def attend(H, alpha):
    """文脈ベクトル c = Σ α_i h_i"""
    return alpha @ H

# ==================== 各フェーズ ====================
def check_phase(H):
    """α=1/S の文脈ベクトルが平均と一致すること、語順を変えても変わらないことを確かめる"""
    S = H.size(0)
    alpha = torch.full((S,), 1.0 / S)
    ctx = attend(H, alpha)
    perm = torch.randperm(S)
    ctx_perm = attend(H[perm], alpha)
    results = {
        "ctx": ctx,
        "mean": H.mean(0),
        "perm_words": [WORDS[i] for i in perm],
        "ctx_perm": ctx_perm,
        "equal_mean": torch.allclose(ctx, H.mean(0)),
        "equal_perm": torch.allclose(ctx, ctx_perm),
    }
    return results

def visualize(r):
    """結果を表示する"""
    fmt = lambda v: " ".join(f"{x:+.3f}" for x in v[:NUM_DIMS_TO_SHOW].tolist())
    print("入力:", " ".join(WORDS))
    print("α=1/S の文脈ベクトル:", fmt(r["ctx"]), "...")
    print("隠れ状態の単純平均  :", fmt(r["mean"]), "...")
    print("一致するか:", r["equal_mean"])
    print("\n語順を入れ替えた入力:", " ".join(r["perm_words"]))
    print("文脈ベクトル        :", fmt(r["ctx_perm"]), "...")
    print("元の語順と一致するか:", r["equal_perm"], "← 語順の情報が消える")

# ==================== 実行 ====================
def main():
    H = build_data()
    results = check_phase(H)
    visualize(results)

if __name__ == "__main__":
    main()
