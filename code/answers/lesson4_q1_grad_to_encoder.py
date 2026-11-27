"""第4回 確認問題1:デコーダの損失から、エンコーダの各入力位置にどれだけ勾配が届くか
   Attention なし(最終状態 h_S だけを渡す)/ あり(全時刻 h_1..h_S を参照)を比較する。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson4_q1_grad_to_encoder.py
"""
import torch, torch.nn as nn

# ==================== 設定 ====================
SEED       = 0
SRC_LEN    = 40      # 入力系列の長さ
EMB_DIM    = 32      # 埋め込みの次元
HIDDEN_DIM = 64      # GRU の隠れ状態の次元
SHOW_POSITIONS = [0, 10, 20, 30, 39]   # 勾配を表示する入力位置

# ==================== 解析 ====================
def grad_per_position(use_attn):
    """デコーダの最初の1ステップの出力から、各入力位置の埋め込みへの勾配の大きさを返す"""
    torch.manual_seed(SEED)
    enc = nn.GRU(EMB_DIM, HIDDEN_DIM, batch_first=True)
    dec = nn.GRUCell(EMB_DIM, HIDDEN_DIM)
    x = torch.randn(1, SRC_LEN, EMB_DIM, requires_grad=True)   # 入力の埋め込み
    y0 = torch.randn(1, EMB_DIM)                               # デコーダの最初の入力(BOS)

    H, hS = enc(x)                       # H: 全時刻の状態 (1, S, h)、hS: 最終状態
    s = dec(y0, hS[0])                   # デコーダの状態
    if use_attn:
        a = torch.einsum("bh,bsh->bs", s, H).softmax(-1)
        ctx = torch.einsum("bs,bsh->bh", a, H)
        out = torch.cat([s, ctx], -1)
    else:
        out = s
    out.sum().backward()
    return x.grad[0].norm(dim=-1)

def visualize(results):
    header = "".join(f"  pos={p:<3d}" for p in SHOW_POSITIONS)
    print(f"{'':14s}{header}")
    for name, g in results.items():
        print(f"{name:14s}" + "".join(f"  {g[p]:.1e}" for p in SHOW_POSITIONS))
    for name, g in results.items():
        print(f"{name}: 先頭(pos=0)の勾配は 末尾(pos={SRC_LEN-1})の {g[0]/g[-1]:.1e} 倍")

# ==================== 実行 ====================
def main():
    results = {"Attention なし": grad_per_position(False),
               "Attention あり": grad_per_position(True)}
    visualize(results)

if __name__ == "__main__":
    main()
