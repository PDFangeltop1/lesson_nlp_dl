import math, torch, torch.nn.functional as F

V, T = 109, 10
target = torch.randint(0, V, (T,))

def ppl(logits):
    return math.exp(F.cross_entropy(logits, target).item())

uniform = torch.zeros(T, V)                       # 全文字が等確率
print(f"一様分布             PPL = {ppl(uniform):.2f}")

for p_correct in [0.5, 0.9, 0.99]:
    # 正解に p_correct、残りを均等に配る(どれも argmax は正解)
    probs = torch.full((T, V), (1 - p_correct) / (V - 1))
    probs[torch.arange(T), target] = p_correct
    print(f"正解に確率 {p_correct:<4}を付与  PPL = {ppl(probs.log()):.2f}   (argmax は全部正解)")
