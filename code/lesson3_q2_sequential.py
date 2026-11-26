import time, torch
torch.manual_seed(0)
B, T, d = 32, 512, 256
x = torch.randn(B, T, d)
W_h, W_x = torch.randn(d, d) * 0.05, torch.randn(d, d) * 0.05

# RNN:時刻ごとに順番に計算するしかない(T回のループ)
t0 = time.perf_counter()
h = torch.zeros(B, d)
for t in range(T):
    h = torch.tanh(h @ W_h + x[:, t] @ W_x)
rnn_time = time.perf_counter() - t0

# Self-Attention 風:全時刻を一度の行列演算で計算できる
t0 = time.perf_counter()
scores = x @ x.transpose(1, 2) / d ** 0.5           # (B, T, T) 全ペアを同時に
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
out = scores.masked_fill(mask, float("-inf")).softmax(-1) @ x
attn_time = time.perf_counter() - t0

print(f"RNN ループ({T}ステップ逐次): {rnn_time*1000:7.1f} ms")
print(f"Attention(全時刻を一括)   : {attn_time*1000:7.1f} ms")
