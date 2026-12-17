# 第3回 確認問題:回答と解説

---

## 基礎1:パープレキシティが 109 のモデルと 1 のモデルは、それぞれどういう状態か(3.7 の結果を使って)

### あなたの回答
> パープレキシティが109のモデルは辞書の単語の一様分布を出力するモデル、1のモデルはちゃんとこれまでの入力を踏まえた一番もっともらしい単語を出力できるモデル

### 評価:大筋は正解(3点を精密化)

### 1. PPL 109 は「何も学んでいない」状態

109個の文字すべてに 1/109 ずつ確率を割り当てる = **毎回109択で完全に迷っている**。3.7 の学習開始時は PPL 102.06 で、ほぼこの状態。
(3.7 は文字単位のモデルなので、109 は「単語」ではなく「文字」の数。)

### 2. PPL 1 は「一番もっともらしいものを選べる」より強い条件

- 「一番もっともらしいものを選べる」= **argmax が正解**
- PPL = 1 = **正解に確率1を付けている**

argmax が全部正解でも、自信が低ければ PPL は1にならない。PPL は「当たったか」ではなく「**どれだけ自信を持って当てたか**」を測る。

```python
# code/answers/lesson3_q1_ppl.py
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
```

実行結果(torch 2.8.0, CPU):

```
一様分布             PPL = 109.00
正解に確率 0.5 を付与  PPL = 2.00   (argmax は全部正解)
正解に確率 0.9 を付与  PPL = 1.11   (argmax は全部正解)
正解に確率 0.99を付与  PPL = 1.01   (argmax は全部正解)
```

### 3. 3.7 の PPL 1.00 は「良いモデル」を意味しない

3.7 で PPL 1.00 になったのは、検証データが学習データに含まれていて**暗記していた**から。現実の文章で PPL が1になることはまずない。**PPL 1 はデータリークを疑うサイン**。

---

## 基礎2:RNN が GPU で並列に学習しにくいのはなぜか

### あなたの回答
> RNNの時刻tの隠れ状態を計算するのに、一個前の隠れ状態が計算済みの必要があるため、時刻tの隠れ状態を得るためにはt回待つ必要がある。

### 評価:正解

### 補足1:並列化できるのは「バッチ方向」だけ

- **バッチ方向**:文どうしは独立なので同時に処理できる。
- **時間方向**:1文の中のトークンは1つずつ順番に計算するしかない。

1ステップあたりの計算は小さな行列積で、それを $T$ 回順に呼ぶため、GPU の大部分が遊ぶ。

### 補足2:Transformer はどう解決したか

学習時は正解の文が全部分かっている(Teacher forcing)ので、Self-Attention は**全時刻の出力を1回の大きな行列積で計算**できる。

| | 逐次ステップ数 | 計算量 |
|---|---|---|
| RNN | $O(T)$ | $O(T d^2)$ |
| Self-Attention | $O(1)$(層ごと) | $O(T^2 d)$ |

注意:**生成(推論)時は Transformer も1トークンずつ逐次的**。並列化の恩恵が大きいのは学習時(第9回 KVキャッシュ)。

### 補足3:実験(CPU では差が出なかった)

```python
# code/answers/lesson3_q2_sequential.py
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
```

実行結果(torch 2.8.0, Mac CPU):

```
RNN ループ(512ステップ逐次):    28.3 ms
Attention(全時刻を一括)   :    31.6 ms
```

CPU ではほぼ同じ(Attention がやや遅い)。理由:Attention は $T^2$ の計算をするので計算量自体は多い/CPU はコア数が少なく一括計算の利点が活きない。**逐次処理をなくす効果が大きく出るのは GPU での大規模学習**。GPU 環境(Colab など)でテンソルを `.cuda()` に載せて試すとよい。

---

## 応用5:bigram では「賃借人は売主に対し代金を支払う」が正しい文と同じ PPL になった。RNN 言語モデルなら区別できる可能性があるのはなぜか

### あなたの回答
> RNNモデルは時刻tの情報を生成するのにちゃんとこれまでの情報を見るので、bigramと違って文の順番を把握していると期待されるからです。

### 評価:正解

### 実験:3.2 と同じ4文で単語単位の LSTM を学習

| 文 | bigram の PPL | LSTM の PPL |
|---|---|---|
| 買主は売主に対し代金を支払う(正しい) | 7.86 | **1.12** |
| 賃借人は売主に対し代金を支払う(おかしい) | 7.86(同じ) | **4.04** |

```python
# code/answers/lesson3_q5_rnn_vs_bigram.py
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
```

実行結果(torch 2.8.0, CPU):

```
PPL=  1.12  買主 は 売主 に 対し 代金 を 支払う 義務 を 負う
            買主:0.26  は:1.00  売主:1.00  に:1.00  対し:1.00  代金:1.00  を:1.00  支払う:1.00  義務:1.00  を:1.00  負う:1.00  </s>:1.00
PPL=  4.04  賃借人 は 売主 に 対し 代金 を 支払う 義務 を 負う
            賃借人:0.26  は:1.00  売主:0.00  に:0.99  対し:1.00  代金:0.00  を:1.00  支払う:1.00  義務:1.00  を:1.00  負う:1.00  </s>:1.00
```

- 「**売主:0.00**」:「賃借人 は」の次は「賃貸人」のはず、と予測。
- 「**代金:0.00**」:4語前の「賃借人」を覚えていて「払うのは賃料のはず」と予測。直前の「対し」しか見ない bigram にはできない判断。

### 補足:「可能性がある」の意味

1. この LSTM は**4文を丸暗記しているだけ**。学習データにない組み合わせは、法律的に正しくても低い確率になる。
2. 正誤を見分けるには、**大量で多様なデータ**から関係を汎化して学ぶ必要がある。
3. 長距離の依存には弱いまま(3.5)。

> RNN は区別するための**構造(全履歴を見られること)**は持っているが、実際に区別できるかは**データと学習次第**。

---

## 導出3:語彙数 $|V|$ の一様分布のモデルの PPL がちょうど $|V|$ になることを示せ

### あなたの回答
> (解答例を依頼)

### 解答

一様分布ではどのトークンにも $P(x_t \mid x_{<t}) = \frac{1}{|V|}$。

$$\text{PPL} = \exp\left(-\frac{1}{T}\sum_{t=1}^{T}\log\frac{1}{|V|}\right) = \exp\left(-\frac{1}{T}\cdot T\cdot(-\log|V|)\right) = \exp(\log|V|) = |V| \qquad\blacksquare$$

- 正解が何でも同じ確率なので、和は単に $T$ 倍になる。
- 「PPL = 平均何択で迷っているか」の直感がそのまま確かめられる。
- 実用:**学習開始時の PPL が $|V|$ 付近でなければ初期化を疑う**。3.7 の開始時は 102(V=109)で正常。第2回コード6では最初の損失 5.28 が $\ln 3=1.1$ から大きく外れていた。

---

## 導出4:LSTM で $\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t)$ を確認せよ

### あなたの回答
> (解答例を依頼)

### 解答

$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$。$f_t, i_t, \tilde c_t$ が $c_{t-1}$ に依存しないとすると、成分ごとに $c_{t,k} = f_{t,k}\, c_{t-1,k} + i_{t,k}\,\tilde c_{t,k}$。

$$\frac{\partial c_{t,k}}{\partial c_{t-1,j}} = \begin{cases} f_{t,k} & (k=j)\\ 0 & (k\neq j)\end{cases}
\quad\Longrightarrow\quad
\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t) \qquad\blacksquare$$

要素ごとの積なので $k$ 番目は $k$ 番目にしか影響しない → 対角行列。

| | 1ステップのヤコビ行列 | $k$ ステップ遡ると |
|---|---|---|
| RNN | $\mathrm{diag}(\tanh'(z_t))\,W_h$ | 同じ $W_h$ が $k$ 回 → 指数的に消える/爆発 |
| LSTM | $\mathrm{diag}(f_t)$ | $\prod f_t$。**$f_t\approx1$ ならほぼそのまま届く** |

- 行列 $W_h$ の掛け算が入らず、$f_t$ は学習で調整できる。
- 3.5 の実験で忘却バイアス 3.0 にすると勾配が届いた理由:$\sigma(3)\approx0.95$、$0.95^{100}\approx 0.006$。

**近似の注意**:実際は $f_t$ などが $h_{t-1}=o_{t-1}\odot\tanh(c_{t-1})$ を通して $c_{t-1}$ に依存するので追加の項があるが、長距離の勾配の主な経路は対角の項。

---

## コード6:3.7 のデータリークを直せ

### あなたの回答
> (解答例を依頼)

### 解答

**修正点は1か所:条文を20回繰り返す「前に」、条文単位で分ける**(第709条だけを検証用に)。

```python
# code/answers/lesson3_q6_fix_leak.py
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
```

実行結果(torch 2.8.0, CPU):

```
語彙数 V=109  検証にしか出てこない文字: 16個 う七上人他任侵保失意故益護負責過
step   0  train_PPL 108.53  val_PPL  107.92
step 100  train_PPL   1.07  val_PPL  185.52
step 200  train_PPL   1.04  val_PPL  269.94
step 300  train_PPL   1.03  val_PPL  345.12
step 400  train_PPL   1.03  val_PPL  396.85
step 500  train_PPL   1.03  val_PPL  450.56
step 600  train_PPL   1.02  val_PPL  463.20
検証PPLが最小だったのは step 25(val_PPL 71.71)
```

### 読み取れること

1. **リークを直すと本当の姿が見える**:学習 PPL 1.02 に対し、検証 PPL は **463**。**一様分布(109)より悪い**。
2. **典型的な過学習曲線**:検証 PPL は step 25 で 71.7 まで下がった後、上がり続けた → Early stopping が必要(第2回 応用5)。
3. **一様分布より悪くなる理由**:暗記した4条文に強い自信を持ち、しかも第709条にしか出ない文字が16個ある(「故」「意」「過」「失」「侵」「責」など)。これらにほぼ確率0を付けるので、1文字ごとに大きな損失が出る。**PPL は自信を持って外すと大きく悪化する**(基礎1)。

### 法律LLMへの教訓

- PPL 1.00 と 463 の差は**データの分け方1つ**で生まれた。モデルは同じ。
- 判例データは**事件単位・条文単位・時期単位**で分けるのが基本。同じ判決文の断片が学習と評価の両方に入らないようにする。
- データが少なすぎると、モデルは汎化を学べず暗記するしかない(第17回)。
