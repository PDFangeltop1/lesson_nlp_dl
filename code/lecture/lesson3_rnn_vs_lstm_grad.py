import torch, torch.nn as nn
torch.manual_seed(0)

T, d = 100, 32
x = torch.randn(1, T, d)

for name, cell in [("RNN(tanh)", nn.RNN(d, d, batch_first=True)),
                   ("LSTM     ", nn.LSTM(d, d, batch_first=True))]:
    x_ = x.clone().requires_grad_(True)
    out, _ = cell(x_)
    out[:, -1].sum().backward()              # 最後の時刻の出力だけを損失にする
    g = x_.grad[0].norm(dim=-1)              # 各時刻の入力に届いた勾配の大きさ
    print(f"{name}  t=99: {g[99]:.2e}  t=90: {g[90]:.2e}  t=50: {g[50]:.2e}  t=0: {g[0]:.2e}")

# 忘却ゲートのバイアスを大きくすると(「最初は覚えておく」側に倒す)
for fb in [1.0, 3.0]:
    lstm = nn.LSTM(d, d, batch_first=True)
    with torch.no_grad():
        for name, p in lstm.named_parameters():
            if "bias" in name:
                p[d:2*d].fill_(fb / 2)       # PyTorch のゲート順は (入力, 忘却, セル, 出力)。bias_ih と bias_hh の和が fb
    x_ = x.clone().requires_grad_(True)
    out, _ = lstm(x_)
    out[:, -1].sum().backward()
    g = x_.grad[0].norm(dim=-1)
    print(f"LSTM 忘却バイアス={fb}  t=99: {g[99]:.2e}  t=90: {g[90]:.2e}  t=50: {g[50]:.2e}  t=0: {g[0]:.2e}")
