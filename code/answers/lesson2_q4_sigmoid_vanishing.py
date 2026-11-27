import torch

# (1) σ'(z) の最大値
z = torch.linspace(-10, 10, 10001, requires_grad=True)
torch.sigmoid(z).sum().backward()
i = z.grad.argmax()
print("max σ' =", z.grad.max().item(), " at z =", round(z[i].item(), 3))

# (2) 10層で勾配がどれだけ届くか:sigmoid vs ReLU
def first_layer_grad(act, depth=10, width=64):
    torch.manual_seed(0)
    layers = [torch.nn.Linear(width, width) for _ in range(depth)]
    x = torch.randn(32, width)
    h = x
    for l in layers:
        h = act(l(h))
    h.sum().backward()
    return [l.weight.grad.abs().mean().item() for l in layers]

for name, act in [("sigmoid", torch.sigmoid), ("relu", torch.relu)]:
    g = first_layer_grad(act)
    print(f"{name:7s}  第1層: {g[0]:.2e}   第10層: {g[-1]:.2e}   比: {g[0]/g[-1]:.2e}")
