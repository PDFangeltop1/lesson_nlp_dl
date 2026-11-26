import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

corpus = [
    "売主 は 買主 に 対し 目的物 を 引き渡す 義務 を 負う",
    "買主 は 売主 に 対し 代金 を 支払う 義務 を 負う",
    "賃借人 は 賃貸人 に 対し 賃料 を 支払う 義務 を 負う",
    "賃貸人 は 賃借人 に 対し 目的物 を 使用 させる 義務 を 負う",
]
sents = [["<s>"] + s.split() + ["</s>"] for s in corpus]
vocab = sorted({w for s in sents for w in s}); stoi = {w: i for i, w in enumerate(vocab)}
V = len(vocab)

class WordLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.lstm, self.out = nn.Embedding(V, 32), nn.LSTM(32, 64, batch_first=True), nn.Linear(64, V)
    def forward(self, x):
        return self.out(self.lstm(self.emb(x))[0])

model = WordLSTM()
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
data = [torch.tensor([stoi[w] for w in s]) for s in sents]
for ep in range(300):
    for s in data:
        loss = F.cross_entropy(model(s[None, :-1])[0], s[1:])
        opt.zero_grad(); loss.backward(); opt.step()

@torch.no_grad()
def show(sent):
    toks = ["<s>"] + sent.split() + ["</s>"]
    ids = torch.tensor([stoi[w] for w in toks])
    p = model(ids[None, :-1])[0].softmax(-1)
    probs = p[torch.arange(len(ids) - 1), ids[1:]]
    ppl = math.exp(-probs.log().mean().item())
    detail = "  ".join(f"{w}:{q:.2f}" for w, q in zip(toks[1:], probs.tolist()))
    print(f"PPL={ppl:6.2f}  {sent}\n            {detail}")

show("買主 は 売主 に 対し 代金 を 支払う 義務 を 負う")
show("賃借人 は 売主 に 対し 代金 を 支払う 義務 を 負う")
