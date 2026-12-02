"""第6回:Transformer ブロックの部品を一から実装し、性質を数値で確かめる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson6_components.py
確かめること
  1. 自作の Multi-head Attention が nn.MultiheadAttention と一致するか
  2. ブロック1つのパラメータ数が 12d^2 + 13d になるか
  3. LayerNorm の出力が、各位置で平均0・分散1になるか
  4. sin/cos の位置符号化:位置を k ずらす操作が「回転行列を掛ける」ことと同じか
  5. RoPE:スコア q·k が「位置の差」だけで決まるか
※ 学習するパラメータがないので train_phase は省略し、check_phase と visualize だけにしている。
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F

# ==================== 設定 ====================
SEED      = 0      # 乱数のシード
D_MODEL   = 64     # 埋め込みの次元 d
NUM_HEADS = 4      # ヘッド数 h
FFN_MULT  = 4      # FFN の中間層の倍率(d_ff = 4d)
SEQ_LEN   = 10     # 系列の長さ
BATCH     = 2      # バッチサイズ
ROPE_BASE = 10000  # RoPE・sin/cos の基数
PE_BASE   = 10000
SHIFT     = 3      # 4,5 でずらす量
POS_PAIRS = [(2, 5), (7, 10), (20, 23)]   # 5 で比べる (Query の位置, Key の位置) の組
ATOL      = 1e-5   # 一致とみなす誤差

# ==================== 部品 ====================
class MultiHeadAttention(nn.Module):
    """h 個のヘッドに分けて Attention を計算し、結合して W_O を掛ける"""
    def __init__(self, d, h):
        super().__init__()
        assert d % h == 0
        self.h, self.dk = h, d // h
        self.Wq, self.Wk, self.Wv, self.Wo = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, causal=True):
        B, n, d = x.shape
        split = lambda t: t.view(B, n, self.h, self.dk).transpose(1, 2)   # (B, h, n, dk)
        Q, K, V = split(self.Wq(x)), split(self.Wk(x)), split(self.Wv(x))
        S = Q @ K.transpose(-2, -1) / math.sqrt(self.dk)                  # (B, h, n, n)
        if causal:
            S = S.masked_fill(~torch.tril(torch.ones(n, n, dtype=torch.bool)), float("-inf"))
        A = S.softmax(-1)
        O = (A @ V).transpose(1, 2).reshape(B, n, d)                      # ヘッドを結合
        return self.Wo(O), A

class FFN(nn.Module):
    """位置ごとの 2層 MLP:d → 4d → d"""
    def __init__(self, d, mult):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, mult * d), nn.Linear(mult * d, d)
    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

class Block(nn.Module):
    """Pre-LN の Transformer ブロック"""
    def __init__(self, d, h, mult):
        super().__init__()
        self.ln1, self.attn, self.ln2, self.ffn = nn.LayerNorm(d), MultiHeadAttention(d, h), nn.LayerNorm(d), FFN(d, mult)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))[0]
        return x + self.ffn(self.ln2(x))

def sinusoidal_pe(n, d):
    pos = torch.arange(n).unsqueeze(1)
    freq = PE_BASE ** (-torch.arange(0, d, 2) / d)          # (d/2,)
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe, freq

def rope(x, pos):
    """x: (..., d)。次元を2つずつ組にして、位置 pos に応じた角度だけ回転させる"""
    d = x.size(-1)
    theta = ROPE_BASE ** (-torch.arange(0, d, 2) / d) * pos
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * torch.cos(theta) - x2 * torch.sin(theta)
    out[..., 1::2] = x1 * torch.sin(theta) + x2 * torch.cos(theta)
    return out

# ==================== 各フェーズ ====================
def check_phase():
    torch.manual_seed(SEED)
    r = {}
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    # 1. nn.MultiheadAttention と比較(同じ重みをコピー)
    mine = MultiHeadAttention(D_MODEL, NUM_HEADS)
    ref = nn.MultiheadAttention(D_MODEL, NUM_HEADS, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mine.Wq.weight, mine.Wk.weight, mine.Wv.weight]))
        ref.in_proj_bias.copy_(torch.cat([mine.Wq.bias, mine.Wk.bias, mine.Wv.bias]))
        ref.out_proj.weight.copy_(mine.Wo.weight); ref.out_proj.bias.copy_(mine.Wo.bias)
    future = torch.triu(torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool), diagonal=1)  # True = 見ない
    out_ref, _ = ref(x, x, x, attn_mask=future)
    r["MHA 一致"] = torch.allclose(mine(x)[0], out_ref, atol=ATOL)

    # 2. パラメータ数
    block = Block(D_MODEL, NUM_HEADS, FFN_MULT)
    n_params = sum(p.numel() for p in block.parameters())
    r["パラメータ数"] = (n_params, 12 * D_MODEL ** 2 + 13 * D_MODEL)

    # 3. LayerNorm
    ln = nn.LayerNorm(D_MODEL)
    y = ln(x * 5 + 3)
    r["LayerNorm 平均・分散"] = (y.mean(-1).abs().max().item(), y.var(-1, unbiased=False).mean().item())

    # 4. sin/cos の位置符号化:PE(pos+k) = R(k) PE(pos)
    pe, freq = sinusoidal_pe(SEQ_LEN + SHIFT, D_MODEL)
    #pe shape: torch.Size([13, 64]), freq shape: torch.Size([32])
    #print("pe shape: {}, freq shape: {}".format(pe.shape, freq.shape))
    
    c, s = torch.cos(SHIFT * freq), torch.sin(SHIFT * freq)
    sin_p, cos_p = pe[:SEQ_LEN, 0::2], pe[:SEQ_LEN, 1::2]
    pred = torch.empty(SEQ_LEN, D_MODEL)
    pred[:, 0::2] = sin_p * c + cos_p * s       # sin(a+b) = sin a cos b + cos a sin b
    pred[:, 1::2] = cos_p * c - sin_p * s       # cos(a+b) = cos a cos b - sin a sin b
    r["sin/cos ずらし=回転"] = torch.allclose(pred, pe[SHIFT:], atol=ATOL)

    # 5. RoPE:スコアは位置の差だけで決まる
    q, k = torch.randn(D_MODEL), torch.randn(D_MODEL)
    r["RoPE スコア"] = [(m, n, (rope(q, m) @ rope(k, n)).item()) for m, n in POS_PAIRS]
    r["RoPE なしの内積"] = (q @ k).item()
    return r

def visualize(r):
    print("1. 自作 MHA = nn.MultiheadAttention:", r["MHA 一致"])
    print(f"2. ブロックのパラメータ数: 実際 {r['パラメータ数'][0]:,}  式 12d^2+13d = {r['パラメータ数'][1]:,}")
    m, v = r["LayerNorm 平均・分散"]
    print(f"3. LayerNorm 後:各位置の平均の絶対値の最大 {m:.1e}、分散の平均 {v:.4f}")
    print("4. sin/cos で位置を", SHIFT, "ずらす = 回転行列を掛ける:", r["sin/cos ずらし=回転"])
    print(f"5. RoPE(位置の差はすべて {SHIFT})")
    for m, n, s in r["RoPE スコア"]:
        print(f"   Query 位置 {m:2d}, Key 位置 {n:2d}: スコア {s:.4f}")
    print(f"   (回転なしの q·k = {r['RoPE なしの内積']:.4f})")

# ==================== 実行 ====================
def main():
    visualize(check_phase())

if __name__ == "__main__":
    main()
