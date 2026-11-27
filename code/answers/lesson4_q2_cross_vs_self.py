"""第4回 確認問題2:Cross-Attention と Self-Attention の違いを、Q・K・V の出どころで確かめる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson4_q2_cross_vs_self.py
"""
import torch, torch.nn as nn

# ==================== 設定 ====================
SEED     = 0
MODEL_DIM = 16                                  # ベクトルの次元
SRC_TOKENS = ["債務者", "が", "履行", "しない"]    # エンコーダ側の文(日本語)
TGT_TOKENS = ["debtor", "fails", "perform"]      # デコーダ側の文(英語)

# ==================== Attention ====================
class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.W_q, self.W_k, self.W_v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
    def forward(self, query_seq, kv_seq, causal=False):
        Q, K, V = self.W_q(query_seq), self.W_k(kv_seq), self.W_v(kv_seq)
        scores = Q @ K.T / K.size(-1) ** 0.5
        if causal:   # 未来の位置を見ないようにする(デコーダの Self-Attention)
            mask = torch.triu(torch.ones_like(scores, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        weights = scores.softmax(-1)
        return weights @ V, weights

# ==================== 可視化 ====================
def show(title, weights, row_labels, col_labels):
    print(f"\n{title}   (行 = Query、列 = Key)")
    print(" " * 10 + "".join(f"{c:>9s}" for c in col_labels))
    for r, row in zip(row_labels, weights):
        print(f"{r:>10s}" + "".join(f"{v:9.2f}" for v in row.tolist()))

# ==================== 実行 ====================
def main():
    torch.manual_seed(SEED)
    src = torch.randn(len(SRC_TOKENS), MODEL_DIM)    # エンコーダ側のベクトル
    tgt = torch.randn(len(TGT_TOKENS), MODEL_DIM)    # デコーダ側のベクトル
    attn = Attention(MODEL_DIM)
    with torch.no_grad():
        _, w = attn(tgt, src)
        show("① Cross-Attention:Q=デコーダ、K・V=エンコーダ", w, TGT_TOKENS, SRC_TOKENS)
        _, w = attn(src, src)
        show("② Self-Attention(エンコーダ):Q・K・V すべて同じ文", w, SRC_TOKENS, SRC_TOKENS)
        _, w = attn(tgt, tgt, causal=True)
        show("③ Self-Attention(デコーダ、因果マスク付き)", w, TGT_TOKENS, TGT_TOKENS)

if __name__ == "__main__":
    main()
