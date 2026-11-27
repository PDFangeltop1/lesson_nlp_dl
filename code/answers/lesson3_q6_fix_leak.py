import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

articles = [
    "第一条 私権は、公共の福祉に適合しなければならない。"
    "権利の行使及び義務の履行は、信義に従い誠実に行わなければならない。"
    "権利の濫用は、これを許さない。",
    "第三条 私権の享有は、出生に始まる。",
    "第九十条 公の秩序又は善良の風俗に反する法律行為は、無効とする。",
    "第四百十五条 債務者がその債務の本旨に従った履行をしないとき又は債務の履行が不能であるときは、"
    "債権者は、これによって生じた損害の賠償を請求することができる。",
    "第七百九条 故意又は過失によって他人の権利又は法律上保護される利益を侵害した者は、"
    "これによって生じた損害を賠償する責任を負う。",
]
# ★修正点:繰り返す「前に」条文単位で分ける(第709条だけを検証用に)
train_text = "".join(articles[:-1]) * 20
val_text = articles[-1]

chars = sorted(set(train_text) | set(val_text))   # 語彙は両方から作る(未知文字を避けるため)
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)
train = torch.tensor([stoi[c] for c in train_text])
val = torch.tensor([stoi[c] for c in val_text])
unseen = sorted(set(val_text) - set(train_text))
print(f"語彙数 V={V}  検証にしか出てこない文字: {len(unseen)}個 {''.join(unseen)}")

class CharLSTM(nn.Module):
    def __init__(self, V, d=64, h=128):
        super().__init__()
        self.emb, self.lstm, self.out = nn.Embedding(V, d), nn.LSTM(d, h, batch_first=True), nn.Linear(h, V)
    def forward(self, x):
        return self.out(self.lstm(self.emb(x))[0])

def batch(src, B=32, T=48):
    i = torch.randint(0, len(src) - T - 1, (B,))
    return (torch.stack([src[j:j+T] for j in i]), torch.stack([src[j+1:j+T+1] for j in i]))

@torch.no_grad()
def ppl(src):
    model.eval()
    logits = model(src[None, :-1])[0]
    model.train()
    return math.exp(F.cross_entropy(logits, src[1:]).item())

model = CharLSTM(V)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
best = (float("inf"), -1)
for step in range(601):
    x, y = batch(train)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 25 == 0:
        v = ppl(val)
        best = min(best, (v, step))
        if step % 100 == 0:
            print(f"step {step:3d}  train_PPL {math.exp(loss.item()):6.2f}  val_PPL {v:7.2f}")
print(f"検証PPLが最小だったのは step {best[1]}(val_PPL {best[0]:.2f})")
