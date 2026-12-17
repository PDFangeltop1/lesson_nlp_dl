# 第3回:言語モデルと RNN・LSTM

> 区分:復習(CS224N 2026 Week 2「Language Models and RNNs」に対応)
> 目標:「言語モデル」の定義と評価(パープレキシティ)を正確に理解し、RNN がなぜ長い文脈を扱えないのかを、数式と実験の両方で説明できるようになる。これが第4〜6回の Attention・Transformer への動機になる。
>
> サンプルコードはすべて `code/` フォルダに保存済みで、実際に実行した出力を載せています(torch 2.8.0, CPU)。

---

## 3.1 言語モデルとは

**言語モデル(LM)**とは、単語(トークン)の並びに確率を割り当てるモデルです。連鎖律で分解すると:

$$P(x_1,\dots,x_T) = \prod_{t=1}^{T} P(x_t \mid x_1,\dots,x_{t-1})$$

つまり「**これまでの文脈から、次のトークンを予測する**」ことが言語モデルのすべてです。

> **2026年でも定義は同じ**:GPT・Claude・Llama などの LLM も、この式の $P(x_t \mid x_{<t})$ を Transformer で計算しているだけです。変わったのは「どうやって計算するか」と「規模」です。

### 何に使えるか

| 使い方 | 例 |
|---|---|
| **生成** | 次のトークンを繰り返しサンプリングする → 文章生成、要約、翻訳、チャット |
| **スコアリング** | 文の自然さを測る → 音声認識・OCR の候補選び(判決書のOCR誤り訂正など) |
| **表現学習** | 次を予測する過程で、文法・知識・推論の能力が身につく → 事前学習(第8・17回) |

---

## 3.2 n-gram 言語モデル(ニューラル以前)

「次の単語は直前の $n-1$ 単語だけで決まる」と仮定(マルコフ仮定)し、数え上げで確率を推定します。

$$P(x_t \mid x_{<t}) \approx P(x_t \mid x_{t-n+1},\dots,x_{t-1}) = \frac{\text{count}(x_{t-n+1},\dots,x_t)}{\text{count}(x_{t-n+1},\dots,x_{t-1})}$$

### 問題点

1. **スパース性**:学習データに一度も出てこない組み合わせは確率0になる。→ スムージング(加算、Kneser-Ney など)で対処。
2. **文脈が短い**:$n$ を大きくするとスパース性が爆発的に悪化するので、実用上 $n\le5$ 程度。
3. **汎化しない**:「賃借人」と「買主」が似ているという知識を共有できない(第1回の one-hot と同じ問題)。

### コード:bigram 言語モデル(`code/lecture/lesson3_ngram.py`)

```python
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
    nll = -sum(math.log(p_bigram(b, a)) for a, b in zip(toks, toks[1:]))
    return math.exp(nll / (len(toks) - 1))

print("P(対し | に) =", round(p_bigram("対し", "に"), 3))
print("P(義務 | 支払う) =", round(p_bigram("義務", "支払う"), 3))
for s in ["買主 は 売主 に 対し 代金 を 支払う 義務 を 負う",       # 学習文
          "賃借人 は 売主 に 対し 代金 を 支払う 義務 を 負う",     # 未見の組み合わせ
          "義務 負う を は 売主 対し に"]:                        # でたらめな語順
    print(f"PPL={perplexity(s):6.2f}  {s}")
```

**実行結果**

```
P(対し | に) = 0.217
P(義務 | 支払う) = 0.143
PPL=  7.86  買主 は 売主 に 対し 代金 を 支払う 義務 を 負う
PPL=  7.86  賃借人 は 売主 に 対し 代金 を 支払う 義務 を 負う
PPL= 21.27  義務 負う を は 売主 対し に
```

**読み取れること**
- でたらめな語順はパープレキシティが約3倍高い → 「不自然さ」を数値で測れている。
- 2文目(賃借人が売主に代金を払う)は**法律的にはおかしい**のに、1文目と同じ値になった。bigram は「賃借人 → は」「は → 売主」という**隣どうし**しか見ないので、主語と目的語の組み合わせの妥当性はまったく判断できない。これが「文脈が短い」ことの具体的な弊害です。

---

## 3.3 パープレキシティ(Perplexity)

$$\text{PPL} = \exp\left(-\frac{1}{T}\sum_{t=1}^{T}\log P(x_t \mid x_{<t})\right) = \exp(\text{平均クロスエントロピー})$$

### 直感

**「モデルが各ステップで平均して何択で迷っているか」**です。

| PPL | 意味 |
|---|---|
| 1 | 次のトークンを完璧に当てている |
| $|V|$(語彙数) | 一様分布と同じ(何も学んでいない) |
| 10 | 平均して「10択」で迷っている |

### 注意点

- **トークナイザが違うモデル同士では比較できない**。文字単位と単語単位では、同じ文でも $T$ が違うため。日本語LLMを比べるときは特に注意(第19回)。
- **PPL が低い ≠ 役に立つ**。法律の質問に正しく答えられるかは別に評価が必要(第16回)。
- 3.6 で見るように、**学習データと評価データが重複していると不当に低くなる**。

---

## 3.4 RNN 言語モデル

### 構造

$$
\begin{aligned}
h_t &= \tanh(W_h h_{t-1} + W_x e_t + b) \\
\hat{y}_t &= \mathrm{softmax}(U h_t + c)
\end{aligned}
$$

$e_t$ は時刻 $t$ のトークンの埋め込み。**同じ重み $W_h, W_x$ を全時刻で使い回す**のが特徴です。

### n-gram と比べた利点

- 理論上、**任意の長さの文脈**を $h_t$ に要約できる。
- 埋め込みを使うので、似た単語の間で知識を共有できる。
- 入力の長さが変わってもモデルのサイズは変わらない。

### 学習:BPTT(Backpropagation Through Time)

時間方向に展開すると、RNN は「重みを共有した $T$ 層の深いネット」になります。損失は各時刻のクロスエントロピーの平均です。

$$L = \frac{1}{T}\sum_{t=1}^{T} L_t, \qquad L_t = -\log \hat{y}_{t}[x_{t+1}]$$

**Teacher forcing**:学習時は、モデルの予測ではなく**正解のトークン**を次の入力に使います。

---

## 3.5 勾配消失・勾配爆発:なぜ長い文脈を学べないか

時刻 $T$ の損失から時刻 $k$ の隠れ状態への勾配は:

$$\frac{\partial L_T}{\partial h_k} = \frac{\partial L_T}{\partial h_T}\prod_{t=k+1}^{T}\frac{\partial h_t}{\partial h_{t-1}}, \qquad \frac{\partial h_t}{\partial h_{t-1}} = \mathrm{diag}\big(\tanh'(z_t)\big)\, W_h$$

**同じ行列 $W_h$ を $T-k$ 回掛けている**のがポイントです。

- $W_h$ の最大特異値 × $\tanh'$ が **1より小さい** → 指数的に0へ(**勾配消失**)
- **1より大きい** → 指数的に発散(**勾配爆発**)

第2回の導出4で見た「sigmoid を10層重ねると勾配が消える」と同じ構造が、**時間方向**に起きています。

### 対策

| 問題 | 対策 |
|---|---|
| 勾配爆発 | **勾配クリッピング**(ノルムが閾値を超えたら縮める)。簡単で効果的 |
| 勾配消失 | **LSTM / GRU**(3.6)、残差接続、そして最終的には **Attention**(第4回〜) |

### 法律文書での意味

「第一項の規定にかかわらず、…(200語)…**この限りでない**。」のように、法律文は**前提と結論が遠く離れている**ことがよくあります。RNN では、結論を予測するときに冒頭の「かかわらず」の情報がほとんど届きません。

### コード:勾配がどこまで届くか(`code/lecture/lesson3_rnn_vs_lstm_grad.py`)

100時刻の系列を入れ、**最後の時刻の出力だけ**から逆伝播して、各時刻の入力に届いた勾配の大きさを測ります。

```python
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
```

**実行結果**

```
RNN(tanh)  t=99: 2.98e+00  t=90: 1.31e-03  t=50: 4.84e-17  t=0: 0.00e+00
LSTM       t=99: 5.53e-01  t=90: 1.04e-02  t=50: 5.72e-11  t=0: 5.49e-22
LSTM 忘却バイアス=1.0  t=99: 8.27e-01  t=90: 4.07e-02  t=50: 1.18e-05  t=0: 6.79e-10
LSTM 忘却バイアス=3.0  t=99: 8.42e-01  t=90: 2.15e-01  t=50: 7.54e-02  t=0: 5.73e-02
```

**読み取れること**
- **RNN**:わずか9ステップ前(t=90)で勾配が約1/2000、50ステップ前で $10^{-17}$、最初の時刻では完全に0(float の下限を割った)。
- **LSTM(既定の初期化)**:RNN よりは届くが、**学習前の状態では LSTM も勾配が消える**。忘却ゲートの出力が約0.5なので、毎ステップ半分ずつ忘れてしまうため。「LSTM にすれば解決」とは限らない。
- **忘却ゲートのバイアスを大きくすると**、100ステップ前まで勾配が届くようになる(バイアス3.0で t=0 でも約0.06)。これが、LSTM を使うときに**忘却ゲートのバイアスを1以上で初期化する**実務上の定番テクニックの理由です。

---

## 3.6 LSTM と GRU

### LSTM(Long Short-Term Memory)

隠れ状態 $h_t$ とは別に、**セル状態 $c_t$**(長期記憶の通り道)を持ちます。

$$
\begin{aligned}
f_t &= \sigma(W_f [h_{t-1}, e_t] + b_f) &&\text{忘却ゲート:過去の記憶をどれだけ残すか}\\
i_t &= \sigma(W_i [h_{t-1}, e_t] + b_i) &&\text{入力ゲート:新しい情報をどれだけ書き込むか}\\
o_t &= \sigma(W_o [h_{t-1}, e_t] + b_o) &&\text{出力ゲート:記憶のどこを外に出すか}\\
\tilde{c}_t &= \tanh(W_c [h_{t-1}, e_t] + b_c) &&\text{新しい記憶の候補}\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t &&\text{記憶の更新(足し算!)}\\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

### なぜ勾配消失が緩和されるか

$$\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t)$$

- RNN では毎ステップ $W_h$ と $\tanh'$ が掛かっていた。
- LSTM のセル状態は**足し算で更新**され、掛かるのは忘却ゲート $f_t$ だけ。$f_t \approx 1$ なら勾配はほぼそのまま過去へ流れる。

> **今につながる点**:「足し算で情報を通す道を作る」という発想は、Transformer の**残差接続** $h + F(h)$(第6回)とまったく同じです。LSTM は「時間方向の残差接続」と見ることもできます。

### GRU(Gated Recurrent Unit)

LSTM を簡略化したもの。セル状態を持たず、ゲートは2つ(更新ゲート $z_t$、リセットゲート $r_t$)。

$$h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde{h}_t$$

パラメータが少なく、性能は LSTM と同程度のことが多い。

### それでも残る RNN の限界

1. **逐次計算**:$h_t$ を計算するには $h_{t-1}$ が必要 → GPU で並列化できず、大規模データで学習できない。**これが Transformer に置き換えられた最大の理由**。
2. **情報のボトルネック**:どんなに長い文脈も、固定サイズの $h_t$ 1本に詰め込むしかない(第4回の Seq2seq で問題になる)。
3. 長い依存は LSTM でも数百ステップが限界。

---

## 3.7 総合コード:条文で文字単位の LSTM 言語モデルを学習する(`code/lecture/lesson3_char_lstm_lm.py`)

民法の条文(第1条、第3条、第90条、第415条、第709条)を使って、文字単位の言語モデルを学習し、パープレキシティと生成を確認します。

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

text = (
    "第一条 私権は、公共の福祉に適合しなければならない。"
    "権利の行使及び義務の履行は、信義に従い誠実に行わなければならない。"
    "権利の濫用は、これを許さない。"
    "第三条 私権の享有は、出生に始まる。"
    "第九十条 公の秩序又は善良の風俗に反する法律行為は、無効とする。"
    "第四百十五条 債務者がその債務の本旨に従った履行をしないとき又は債務の履行が不能であるときは、"
    "債権者は、これによって生じた損害の賠償を請求することができる。"
    "第七百九条 故意又は過失によって他人の権利又は法律上保護される利益を侵害した者は、"
    "これによって生じた損害を賠償する責任を負う。"
) * 20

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

print(f"語彙数 V={V}  一様分布のPPL={V}")
for step in range(601):
    x, y = batch(train)
    logits, _ = model(x)
    loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 150 == 0:
        print(f"step {step:3d}  train_loss {loss.item():.3f}  val_PPL {val_ppl():.2f}")

@torch.no_grad()
def generate(prompt, n=40, temperature=0.8):
    model.eval()
    x = torch.tensor([[stoi[c] for c in prompt]])
    logits, state = model(x)
    out = prompt
    for _ in range(n):
        p = F.softmax(logits[0, -1] / temperature, dim=-1)
        nxt = torch.multinomial(p, 1).item()
        out += itos[nxt]
        logits, state = model(torch.tensor([[nxt]]), state)
    return out

torch.manual_seed(1)
print("生成:", generate("債務者が"))
print("生成:", generate("故意又は"))
```

**実行結果**

```
語彙数 V=109  一様分布のPPL=109
step   0  train_loss 4.693  val_PPL 102.06
step 150  train_loss 0.054  val_PPL 1.01
step 300  train_loss 0.040  val_PPL 1.01
step 450  train_loss 0.037  val_PPL 1.00
step 600  train_loss 0.031  val_PPL 1.00
生成: 債務者がその債務の本旨に従った履行をしないとき又は債務の履行が不能であるときは、債権者は
生成: 故意又は過失によって他人の権利又は法律上保護される利益を侵害した者は、これによって生じた
```

### ⚠️ この結果は「成功」ではない:データリークの実例

- 学習開始時の PPL は約102で、一様分布(109)とほぼ同じ → 正しい。
- 150ステップで **検証 PPL が 1.01** になり、条文を一字一句そのまま生成している。

一見すると完璧ですが、これは**意図的に残した落とし穴**です。テキストを `* 20` で20回繰り返してから 9:1 に分割しているので、**検証データの文章は学習データにもそっくり含まれています**。モデルは条文を暗記しただけで、「汎化したかどうか」はまったく測れていません。

> **法律LLMでの教訓**:判例データでは、同じ判決文が複数のデータベースに重複して収録されていたり、上級審の判決が下級審の判決文を大量に引用していたりします。**重複除去(dedup)をせずに学習・評価データを分けると、評価が不当に良く見えます**。これは第16回(評価)と第17回(事前学習データ)の重要テーマです。

---

## 3.8 生成:温度とサンプリング(第9回の予告)

3.7 の `generate` では、次のトークンを確率分布からサンプリングしています。

$$p_i = \frac{\exp(z_i/\tau)}{\sum_j \exp(z_j/\tau)}$$

| 温度 $\tau$ | 振る舞い |
|---|---|
| $\tau\to 0$ | 最も確率の高いトークンだけを選ぶ(greedy)。安定だが単調 |
| $\tau = 1$ | モデルの分布どおり |
| $\tau > 1$ | 分布が平らになり、多様だが破綻しやすい |

法律文書の生成では、事実と異なる内容を避けたいので低めの温度(0〜0.3)を使うことが多いです。

---

## 3.9 2015年から変わったこと・変わっていないこと

| 変わっていない | 変わった |
|---|---|
| 言語モデルの定義 $P(x_t \mid x_{<t})$ | 計算するモデル:RNN/LSTM → **Transformer** |
| パープレキシティによる評価 | 単位:単語 → **サブワード**(BPE、第19回) |
| Teacher forcing による学習 | 規模:数百万語 → **数兆トークン** |
| 勾配クリッピング | 言語モデルの位置づけ:翻訳や音声認識の部品 → **それ自体が汎用AI** |
| 「足し算で情報を通す」発想(LSTM → 残差接続) | RNN 系の再評価:Mamba などの状態空間モデル(SSM)が、並列学習できる RNN として研究されている |

---

## 3.10 まとめ

- 言語モデルは「次のトークンを予測する」モデル。この定義は今の LLM でも同じ。
- パープレキシティは「平均何択で迷っているか」。トークナイザが違うと比較できず、データの重複があると不当に低くなる。
- RNN は同じ $W_h$ を何度も掛けるので、勾配が指数的に消える(実験では50ステップで $10^{-17}$)。
- LSTM はセル状態を**足し算で更新**して勾配を通すが、**初期化(忘却ゲートのバイアス)次第**で効果が大きく変わる。
- RNN の根本的な限界は「並列化できない」ことと「固定サイズの $h_t$ に全部詰め込む」こと。これを解決するのが Attention。

---

## 確認問題

**基礎**
1. パープレキシティが 109 のモデルと 1 のモデルは、それぞれどういう状態ですか？ 3.7 の実行結果を使って説明してください。
2. RNN が GPU で並列に学習しにくいのはなぜですか？

**導出**
3. 語彙数 $|V|$ の一様分布のモデルのパープレキシティが、ちょうど $|V|$ になることを示してください。
4. LSTM で $\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t)$ となることを、3.6 の式から確認してください(ゲート $f_t$ 自体が $c_{t-1}$ に依存しない、という近似の下でかまいません)。

**応用(法律)**
5. 3.2 の bigram モデルでは、「賃借人は売主に対し代金を支払う」という法律的におかしい文が、正しい文と同じパープレキシティになりました。RNN 言語モデルなら、この2つを区別できる可能性があるのはなぜですか？

**コード**
6. 3.7 のコードのデータリークを直してください。ヒント:`* 20` で繰り返す前に、条文単位で学習用と検証用に分ける(たとえば第709条だけを検証に回す)。直した後、検証 PPL はどうなるか予想し、実際に確かめてください。
