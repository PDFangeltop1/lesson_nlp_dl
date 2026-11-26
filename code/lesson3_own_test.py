from collections import Counter, defaultdict
import math

corpus = [
    "売主 は 買主 に 対し 目的物 を 引き渡す 義務 を 負う",
    "買主 は 売主 に 対し 代金 を 支払う 義務 を 負う",
    "賃借人 は 賃貸人 に 対し 賃料 を 支払う 義務 を 負う",
    "賃貸人 は 賃借人 に 対し 目的物 を 使用 させる 義務 を 負う",
]
sents = [["<s>"] + s.split() + ["</s>"] for s in corpus]
uni = Counter(w for s in sents for w in s)

bi = defaultdict(Counter)

for s in sents:
    for a, b in zip(s, s[1:]):
        bi[a][b] += 1
V = len(uni)

def p_bigram(b, a, k=1.0):                 # 加算(Laplace)スムージング
    return (bi[a][b] + k) / (sum(bi[a].values()) + k * V)

def perplexity(sent):
    toks = ["<s>"] + sent.split() + ["</s>"]
    for a, b in zip(toks, toks[1:]):
        pass
    nll = -sum(math.log(p_bigram(b, a)) for a, b in zip(toks, toks[1:]))
    return math.exp(nll / (len(toks) - 1))

print("P(対し | に) =", round(p_bigram("対し", "に"), 3))
print("P(義務 | 支払う) =", round(p_bigram("義務", "支払う"), 3))
for s in ["買主 は 売主 に 対し 代金 を 支払う 義務 を 負う",       # 学習文
          "賃借人 は 売主 に 対し 代金 を 支払う 義務 を 負う",     # 未見の組み合わせ
          "義務 負う を は 売主 対し に"]:                        # でたらめな語順
    print(f"PPL={perplexity(s):6.2f}  {s}")
