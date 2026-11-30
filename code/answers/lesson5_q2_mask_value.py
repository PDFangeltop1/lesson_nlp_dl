"""第5回 基礎2:マスクする位置に 0 を入れると何が起きるか(-inf と比べる)
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson5_q2_mask_value.py
※ 学習するパラメータがないので train_phase は省略し、check_phase と visualize だけにしている。
"""
import math
import torch

# ==================== 設定 ====================
SEED       = 0     # 乱数のシード
SEQ_LEN    = 4     # 系列の長さ
D_K        = 8     # Q・K・V の次元
QUERY_POS  = 1     # 重みを表示する Query の位置(位置 2,3 が未来)
CHANGE_POS = 3     # 書き換える未来の位置
NEG_SCORES = [-1.0, -2.0]   # 例2:過去のスコアがすべて負のときの値(位置0,1)
FILL_VALUES = {"-inf": float("-inf"), "0": 0.0}  # マスク位置に入れる値

# ==================== 各フェーズ ====================
def masked_weights(scores, fill):
    mask = torch.tril(torch.ones(scores.size(-1), scores.size(-1), dtype=torch.bool))
    return scores.masked_fill(~mask, fill).softmax(-1)

def check_phase():
    torch.manual_seed(SEED)
    Q, K, V = (torch.randn(SEQ_LEN, D_K) for _ in range(3))
    S = Q @ K.T / math.sqrt(D_K)
    r = {"weights": {}, "leak": {}}
    for name, fill in FILL_VALUES.items():
        r["weights"][name] = masked_weights(S, fill)[QUERY_POS]
        # 未来の位置の Value を書き換えたとき、位置 QUERY_POS の出力が変わるか
        V2 = V.clone(); V2[CHANGE_POS] += 10
        out1 = masked_weights(S, fill) @ V
        out2 = masked_weights(S, fill) @ V2
        r["leak"][name] = (out1[QUERY_POS] - out2[QUERY_POS]).abs().max().item()
    # 例2:過去のスコアが負だと、0 を入れた未来の位置のほうが重くなる
    s = torch.tensor(NEG_SCORES + [0.0] * (SEQ_LEN - len(NEG_SCORES)))
    r["neg_example"] = s.softmax(-1)
    return r

def visualize(r):
    print(f"位置 {QUERY_POS} の Query の重み(位置 {QUERY_POS+1} 以降は未来)")
    for name, w in r["weights"].items():
        print(f"  マスク値 {name:>4}: " + " ".join(f"{v:.3f}" for v in w.tolist()))
    print(f"\n未来の位置 {CHANGE_POS} の Value を書き換えたときの、位置 {QUERY_POS} の出力の変化")
    for name, d in r["leak"].items():
        print(f"  マスク値 {name:>4}: {d:.3f}")
    print(f"\n過去のスコアが {NEG_SCORES}、未来に 0 を入れた場合の重み:")
    print("  " + " ".join(f"{v:.3f}" for v in r["neg_example"].tolist()))

# ==================== 実行 ====================
def main():
    visualize(check_phase())

if __name__ == "__main__":
    main()
