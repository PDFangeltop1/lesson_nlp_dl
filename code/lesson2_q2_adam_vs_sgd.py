import torch

def train(opt_cls, steps=1000, rare_every=100, **kw):
    emb = torch.nn.Embedding(2, 4)            # 0:「の」 1:「瑕疵」
    torch.nn.init.zeros_(emb.weight)
    target = torch.ones(4)
    opt = opt_cls(emb.parameters(), **kw)
    for t in range(steps):
        ids = torch.tensor([0, 1]) if t % rare_every == 0 else torch.tensor([0])
        loss = ((emb(ids) - target) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return emb.weight.detach()

for name, cls, kw in [("SGD ", torch.optim.SGD, {"lr": 0.01}),
                      ("Adam", torch.optim.Adam, {"lr": 0.01})]:
    w = train(cls, **kw)
    print(name, "の:", round(w[0].mean().item(), 3), " 瑕疵:", round(w[1].mean().item(), 3))
