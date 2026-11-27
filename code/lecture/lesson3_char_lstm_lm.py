import math, torch, torch.nn as nn, torch.nn.functional as F
import sys
torch.manual_seed(0)

text_train = (
    "第一条 私権は、公共の福祉に適合しなければならない。"
    "権利の行使及び義務の履行は、信義に従い誠実に行わなければならない。"
    "権利の濫用は、これを許さない。"
    "第三条 私権の享有は、出生に始まる。"
    "第九十条 公の秩序又は善良の風俗に反する法律行為は、無効とする。"
    "第四百十五条 債務者がその債務の本旨に従った履行をしないとき又は債務の履行が不能であるときは、"
    "債権者は、これによって生じた損害の賠償を請求することができる。"
)
text_val = (
    "第七百九条 故意又は過失によって他人の権利又は法律上保護される利益を侵害した者は、"
    "これによって生じた損害を賠償する責任を負う。"
)
text =  text_train*20 + text_val*20
chars = sorted(set(text))

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text])
n = int(len(data) * 0.9)
train, val = data[:n], data[n:]
V = len(chars)

class CharLSTM(nn.Module):
    def __init__(self, V, d=64, h=128):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.lstm = nn.LSTM(d, h, batch_first=True)
        self.out = nn.Linear(h, V)
    def forward(self, x, state=None):
        h, state = self.lstm(self.emb(x), state)
        return self.out(h), state

def batch(src, B=32, T=48):
    i = torch.randint(0, len(src) - T - 1, (B,))
    x = torch.stack([src[j:j+T] for j in i])
    y = torch.stack([src[j+1:j+T+1] for j in i])     # 1文字ずらしたものが正解
    return x, y

model = CharLSTM(V)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

@torch.no_grad()
def val_ppl():
    model.eval()
    x, y = val[:-1].unsqueeze(0), val[1:].unsqueeze(0)
    logits, _ = model(x)
    model.train()
    return math.exp(F.cross_entropy(logits.view(-1, V), y.view(-1)).item())

@torch.no_grad()
def generate(prompt, n=40, temperature=0.8):
    model.eval()
    x = torch.tensor([[stoi[c] for c in prompt]])
    print(prompt)
    print(x.shape)
    
    logits, state = model(x)
    out = prompt
    for _ in range(n):
        p = F.softmax(logits[0, -1] / temperature, dim=-1)
        nxt = torch.multinomial(p, 1).item()
        out += itos[nxt]
        logits, state = model(torch.tensor([[nxt]]), state)
    return out

if __name__ == "__main__":
    #print(stoi)
    #print(itos)
    #print(len(text))
    #print(data.shape)
    #sys.exit()

    epoch=601
    print(f"語彙数 V={V}  一様分布のPPL={V}")
    for step in range(epoch):
        x, y = batch(train)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 150 == 0:
            print(f"step {step:3d}  train_loss {loss.item():.3f}  val_PPL {val_ppl():.2f}")


    torch.manual_seed(1)
    print("生成:", generate("債務者が"))
    print("生成:", generate("故意又は"))
