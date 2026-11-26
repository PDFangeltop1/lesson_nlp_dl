import torch, torch.nn as nn, torch.nn.functional as F

docs = [
    ("売主 は 買主 に 対し 契約 の 履行 を 請求 する", 0),
    ("賃借人 は 賃料 を 支払う 義務 を 負う",          0),
    ("人 を 殺した 者 は 死刑 又は 懲役 に 処する",     1),
    ("他人 の 財物 を 窃取 した 者 は 窃盗 の 罪",      1),
    ("株式会社 は 取締役 会 を 置く こと が できる",     2),
    ("株主 総会 は 取締役 を 選任 する",               2),
]
vocab = {w: i for i, w in enumerate(sorted({w for d, _ in docs for w in d.split()}))}
X = [torch.tensor([vocab[w] for w in d.split()]) for d, _ in docs]
Y = torch.tensor([y for _, y in docs])

class AvgMLP(nn.Module):
    def __init__(self, V, init, d=32, h=64, k=3):
        super().__init__()
        self.emb, self.fc1, self.fc2 = nn.Embedding(V, d), nn.Linear(d, h), nn.Linear(h, k)
        init(self.fc1.weight)
    def forward(self, xs, return_hidden=False):
        x = torch.stack([self.emb(i).mean(0) for i in xs])
        z = self.fc1(x)
        out = self.fc2(F.relu(z))
        return (out, z) if return_hidden else out

inits = {
    "He      ": lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"),
    "N(0,5^2)": lambda w: nn.init.normal_(w, 0, 5.0),
}
for name, init in inits.items():
    torch.manual_seed(0)
    m = AvgMLP(len(vocab), init)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.01)
    with torch.no_grad():
        _, z = m(X, return_hidden=True)
    print(f"[{name}] fc1出力の標準偏差: {z.std():.2f}")
    for ep in range(201):
        loss = F.cross_entropy(m(X), Y)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep in (0, 10, 50, 200):
            print(f"   epoch {ep:3d}  loss {loss.item():.4f}")
