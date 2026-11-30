"""第5回:Self-Attention の基本性質を数値で確かめる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson5_attention_basics.py
確かめること
  1. 手計算できる小さな例(3トークン、2次元)
  2. 自作の実装と PyTorch 標準の F.scaled_dot_product_attention が一致するか
  3. 因果マスク:未来のトークンを変えても、過去の位置の出力が変わらないか
  4. 置換同変性:語順を入れ替えると、出力も同じように入れ替わるだけか
  5. 逆伝播の式(講義 5.7 節)が autograd と一致するか
※ 学習するパラメータがないので train_phase は省略し、check_phase と visualize だけにしている。
"""
import math
import torch, torch.nn.functional as F
import sys

# ==================== 設定 ====================
SEED      = 0    # 乱数のシード
SEQ_LEN   = 6    # 2〜4 で使う系列の長さ n 
D_MODEL   = 16   # 2〜4 で使う埋め込みの次元 d
D_HEAD    = 8    # Q・K・V の次元  dk,dv
CHANGE_POS = 4   # 3 で書き換える(未来の)位置 
ATOL      = 1e-6 # 一致とみなす誤差

# 1 の手計算用:3トークン、2次元。W_Q = W_K = W_V = 単位行列とする
TOY_X = [[1.0, 0.0],   # トークン1
         [0.0, 1.0],   # トークン2
         [1.0, 1.0]]   # トークン3

# ==================== 実装 ====================
def attention(Q, K, V, mask=None):
    """scaled dot-product attention。mask は True の位置を見てよい"""
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ V, weights

def causal_mask(n):
    """下三角(自分と過去だけ True)"""
    return torch.tril(torch.ones(n, n, dtype=torch.bool))

# ==================== 各フェーズ ====================
def check_phase():
    torch.manual_seed(SEED)
    r = {}
    # 1. 手計算の例
    X = torch.tensor(TOY_X)
    r["toy_out"], r["toy_w"] = attention(X, X, X)
    r["toy_scores"] = X @ X.T / math.sqrt(X.size(-1))

    # 2. 標準実装との一致
    X = torch.randn(SEQ_LEN, D_MODEL)
    Wq, Wk, Wv = (torch.randn(D_MODEL, D_HEAD) / math.sqrt(D_MODEL) for _ in range(3))
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    mine, _ = attention(Q, K, V, causal_mask(SEQ_LEN))
    ref = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    r["match_sdpa"] = torch.allclose(mine, ref, atol=ATOL)

    # 3. 因果マスク:未来の位置 CHANGE_POS のトークンを書き換える
    X2 = X.clone(); X2[CHANGE_POS] = torch.randn(D_MODEL)
    def run(x, mask):
        return attention(x @ Wq, x @ Wk, x @ Wv, mask)[0]
    for name, mask in [("マスクあり", causal_mask(SEQ_LEN)), ("マスクなし", None)]:
        diff = (run(X, mask) - run(X2, mask)).abs().max(dim=-1).values
        r[f"diff_{name}"] = diff

    #sys.exit()


    # 4. 置換同変性(マスクなし)
    perm = torch.randperm(SEQ_LEN)
    out = run(X, None); out_p = run(X[perm], None)
    r["perm"] = perm
    r["equivariant"] = torch.allclose(out[perm], out_p, atol=ATOL)

    # 5. 逆伝播を手で書いた式と autograd の比較(マスクなし)
    Q = Q.clone().requires_grad_(True); K = K.clone().requires_grad_(True); V = V.clone().requires_grad_(True)
    O, A = attention(Q, K, V)
    dO = torch.randn_like(O)                    # 上流から来た勾配(任意)
    O.backward(dO)
    scale = 1 / math.sqrt(Q.size(-1))
    A = A.detach()
    dV = A.T @ dO
    dA = dO @ V.detach().T
    dS = A * (dA - (dA * A).sum(-1, keepdim=True))   # softmax のヤコビアン diag(a) - a a^T

    tmpA = (dA * A).sum(-1, keepdim=True)
    tmpsubA = dA - tmpA
    print("dA shape: {}, A.shape: {}, tmpA: {}, tmpsubA: {}".format(dA.shape,A.shape, tmpA.shape,tmpsubA.shape))
    
    dQ = dS @ K.detach() * scale
    dK = dS.T @ Q.detach() * scale
    r["grad_ok"] = {n: torch.allclose(m, g, atol=ATOL) for n, m, g in
                    [("dQ", dQ, Q.grad), ("dK", dK, K.grad), ("dV", dV, V.grad)]}
    return r

def visualize(r):
    fmt = lambda M: "\n".join("    " + " ".join(f"{v:6.3f}" for v in row) for row in M.tolist())
    print("1. 手計算の例(X を Q=K=V として使う)")
    print("  スコア QK^T/√2:\n" + fmt(r["toy_scores"]))
    print("  重み softmax:\n" + fmt(r["toy_w"]))
    print("  出力:\n" + fmt(r["toy_out"]))

    print("\n2. 自作実装 = F.scaled_dot_product_attention:", r["match_sdpa"])


    print(f"\n3. 位置 {CHANGE_POS} のトークンを書き換えたときの、各位置の出力の変化(最大絶対値)")
    for name in ["マスクあり", "マスクなし"]:
        print(f"  {name}: " + " ".join(f"{v:.3f}" for v in r[f"diff_{name}"].tolist()))
    print(f"\n4. 語順を {r['perm'].tolist()} に入れ替えると、出力も同じ順に入れ替わるだけか:", r["equivariant"])
    print("\n5. 手で書いた逆伝播 = autograd:", r["grad_ok"])

# ==================== 実行 ====================
def main():
    visualize(check_phase())

if __name__ == "__main__":
    main()
