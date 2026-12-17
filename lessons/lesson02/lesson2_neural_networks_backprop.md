# 第2回:ニューラルネットと Backprop

> 区分:復習(CS224N 2026 Week 2「Backpropagation and Neural Network Basics」に対応)
> 目標:行列で微分を書けるようになり、「なぜ学習がうまくいく/いかないのか」を説明できるようになる。後の Transformer・LoRA・DPO の理解はすべてここが土台になる。

---

## 2.1 ニューラルネットの基本形

1層の全結合層(線形変換 + 非線形関数):

$$h = f(Wx + b), \quad x\in\mathbb{R}^{n},\ W\in\mathbb{R}^{m\times n},\ b\in\mathbb{R}^{m}$$

これを重ねたものが多層パーセプトロン(MLP)です。

$$\hat{y} = \mathrm{softmax}\big(U\, f(Wx+b) + c\big)$$

### なぜ非線形関数が必要か

$f$ がなければ $U(Wx) = (UW)x$ となり、何層重ねても**1つの線形変換**と同じになります。非線形関数があるから、複雑な境界を表現できます。

### 主な活性化関数

| 名前 | 式 | 特徴 | 使われる場所 |
|---|---|---|---|
| sigmoid | $\sigma(z)=\frac{1}{1+e^{-z}}$ | 出力が0〜1。端で勾配が消える | ゲート(LSTM)、二値分類の出力 |
| tanh | $\tanh(z)$ | 出力が−1〜1。端で勾配が消える | RNN の隠れ状態 |
| ReLU | $\max(0,z)$ | 計算が軽い。正の領域で勾配は1 | 2015年頃からの標準 |
| GELU | $z\,\Phi(z)$ | ReLU を滑らかにしたもの | BERT、GPT-2 |
| SwiGLU | $(\mathrm{Swish}(xW_1)\odot xW_2)W_3$ | ゲート付きで表現力が高い | Llama 以降の LLM の標準 |

> **2015年からの変化**:cs224d の頃は tanh・sigmoid が中心でしたが、今の LLM の FFN 層は **SwiGLU** がほぼ標準です。第6回で扱います。

---

## 2.2 損失関数:クロスエントロピー

正解ラベルが $y$(one-hot)、予測が $\hat{y}=\mathrm{softmax}(z)$ のとき:

$$L = -\sum_i y_i \log \hat{y}_i = -\log \hat{y}_{\text{正解}}$$

**意味**:正解クラスに付けた確率の対数にマイナスを付けたもの。正解の確率が1なら損失は0、確率が0に近いほど損失は無限大に近づきます。

> LLM の事前学習の損失も**まったく同じ式**です。「次のトークン」が正解ラベルで、語彙全体(数万〜数十万)が分類のクラスになります。

---

## 2.3 行列微分:覚えるべき4つの形

Backprop を手で追えるようになるには、次の4つを覚えておけば十分です。$\delta = \frac{\partial L}{\partial(\text{出力})}$ を「上流から来た勾配」と呼びます。

### ① 線形層 $z = Wx + b$

$$\frac{\partial L}{\partial W} = \delta\, x^\top,\qquad \frac{\partial L}{\partial x} = W^\top \delta,\qquad \frac{\partial L}{\partial b} = \delta$$

**形のチェックで覚える**:$W$ は $m\times n$ なので、勾配も $m\times n$ でなければなりません。$\delta$ は $m\times 1$、$x^\top$ は $1\times n$ なので、$\delta x^\top$ が $m\times n$ になります。**迷ったら形(shape)を合わせる**のが最大のコツです。

### ② 要素ごとの活性化関数 $h = f(z)$

$$\frac{\partial L}{\partial z} = \delta \odot f'(z)$$

$\odot$ は要素ごとの積です。ReLU なら $f'(z)$ は「$z>0$ なら1、そうでなければ0」。

### ③ softmax + クロスエントロピー

$$\frac{\partial L}{\partial z} = \hat{y} - y$$

第1回で出てきた「**予測 − 正解**(期待 − 観測)」の形です。

**導出**:$L = -z_k + \log\sum_j e^{z_j}$(正解を $k$ とする)を $z_i$ で微分すると

$$\frac{\partial L}{\partial z_i} = -\mathbb{1}[i=k] + \frac{e^{z_i}}{\sum_j e^{z_j}} = \hat{y}_i - y_i$$

### ④ ミニバッチ(行列入力)$Z = XW^\top$($X$ は $B\times n$)

$$\frac{\partial L}{\partial W} = \Delta^\top X,\qquad \frac{\partial L}{\partial X} = \Delta W$$

$\Delta$ は $B\times m$ の勾配です。バッチ内の各サンプルの勾配を**足し合わせた**形になっています。

---

## 2.4 Backprop = 計算グラフ上の連鎖律

### 2層 MLP の順伝播と逆伝播

**順伝播**

$$z_1 = W_1x+b_1,\quad h = \mathrm{ReLU}(z_1),\quad z_2 = W_2h+b_2,\quad \hat{y}=\mathrm{softmax}(z_2),\quad L=\mathrm{CE}(\hat{y},y)$$

**逆伝播**(上の4つの形を後ろから順に適用するだけ)

$$
\begin{aligned}
\delta_2 &= \hat{y}-y &&\text{(③)}\\
\tfrac{\partial L}{\partial W_2} &= \delta_2 h^\top,\quad \tfrac{\partial L}{\partial b_2}=\delta_2 &&\text{(①)}\\
\tfrac{\partial L}{\partial h} &= W_2^\top \delta_2 &&\text{(①)}\\
\delta_1 &= \tfrac{\partial L}{\partial h}\odot \mathbb{1}[z_1>0] &&\text{(②)}\\
\tfrac{\partial L}{\partial W_1} &= \delta_1 x^\top,\quad \tfrac{\partial L}{\partial b_1}=\delta_1 &&\text{(①)}
\end{aligned}
$$

**ポイント**
- 順伝播で計算した $z_1, h$ を**保存しておく**必要があります。これがメモリ消費の主な原因で、LLM 学習で「activation checkpointing」(保存せず再計算する)が使われる理由です。
- 逆伝播の計算量は順伝播のおよそ2倍です。学習全体で「順伝播の約3倍」と見積もるのが定番で、第17回のスケーリングの計算($6ND$ の式)にも出てきます。

---

## 2.5 コード①:手書きの Backprop を autograd で検算する

```python
import torch
torch.manual_seed(0)

# 例:条文の特徴ベクトル(n=4)から3クラス(民法/刑法/商法)を分類
n, m, k = 4, 5, 3
x = torch.randn(n, 1)
y = torch.tensor([[0.], [1.], [0.]])   # 正解は「刑法」

W1 = torch.randn(m, n, requires_grad=True); b1 = torch.zeros(m, 1, requires_grad=True)
W2 = torch.randn(k, m, requires_grad=True); b2 = torch.zeros(k, 1, requires_grad=True)

# --- 順伝播 ---
z1 = W1 @ x + b1
h  = torch.relu(z1)
z2 = W2 @ h + b2
y_hat = torch.softmax(z2, dim=0)
L = -(y * torch.log(y_hat)).sum()

# --- autograd ---
L.backward()

# --- 手書きの逆伝播 ---
with torch.no_grad():
    d2  = y_hat - y                    # ③
    gW2 = d2 @ h.T                     # ①
    dh  = W2.T @ d2                    # ①
    d1  = dh * (z1 > 0).float()        # ②
    gW1 = d1 @ x.T                     # ①

print("W2 一致:", torch.allclose(gW2, W2.grad, atol=1e-6))
print("W1 一致:", torch.allclose(gW1, W1.grad, atol=1e-6))
# W2 一致: True / W1 一致: True
```

> **学習のコツ**:自分で導出した勾配は、必ず autograd か**数値微分**($\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}$)で検算する習慣をつけましょう。CS224N の A2 もこの形式です。

### 数値微分での勾配チェック

```python
def grad_check(f, param, eps=1e-5):
    """param の各要素について数値微分を計算する"""
    num = torch.zeros_like(param)
    flat = param.data.view(-1)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + eps; lp = f().item()
        flat[i] = old - eps; lm = f().item()
        flat[i] = old
        num.view(-1)[i] = (lp - lm) / (2 * eps)
    return num

def loss_fn():
    h = torch.relu(W1 @ x + b1)
    return -(y * torch.log_softmax(W2 @ h + b2, dim=0)).sum()

num_gW1 = grad_check(loss_fn, W1)
print("数値微分との最大誤差:", (num_gW1 - W1.grad).abs().max().item())  # 1e-6 程度
```

---

## 2.6 重みの初期化

### なぜ重要か

層を通るたびに出力の分散が**大きくなりすぎる**(爆発)か**小さくなりすぎる**(消失)と、深いネットは学習できません。

$z=\sum_{i=1}^{n} w_i x_i$ で、$w_i, x_i$ が独立で平均0なら

$$\mathrm{Var}(z) = n\,\mathrm{Var}(w)\,\mathrm{Var}(x)$$

分散を保つには $\mathrm{Var}(w) = 1/n$ にすればよい、というのが基本的な考え方です。

| 手法 | $\mathrm{Var}(w)$ | 向いている活性化関数 |
|---|---|---|
| Xavier(Glorot) | $\frac{2}{n_{in}+n_{out}}$ | tanh、sigmoid |
| He(Kaiming) | $\frac{2}{n_{in}}$ | ReLU(半分が0になる分を補う) |
| GPT-2 系 | $\mathcal{N}(0, 0.02^2)$、残差の出力層は $1/\sqrt{2L}$ 倍 | Transformer |

```python
import torch, torch.nn as nn

def activation_stats(init_fn, depth=20, width=512):
    x = torch.randn(1000, width)
    for _ in range(depth):
        W = torch.empty(width, width); init_fn(W)
        x = torch.relu(x @ W.T)
    return x.std().item()

print("N(0,1)     :", activation_stats(lambda W: nn.init.normal_(W, 0, 1)))        # 爆発(inf/巨大)
print("N(0,0.01)  :", activation_stats(lambda W: nn.init.normal_(W, 0, 0.01)))     # 消失(≈0)
print("He(Kaiming):", activation_stats(lambda W: nn.init.kaiming_normal_(W, nonlinearity='relu')))  # ≈1 前後で安定
```

---

## 2.7 最適化:SGD から AdamW へ

### SGD

$$\theta \leftarrow \theta - \eta\, g$$

### Momentum

$$m \leftarrow \beta m + g,\qquad \theta \leftarrow \theta - \eta m$$

過去の勾配の方向を引き継ぐので、谷を左右に揺れながら進むのを抑えられます。

### Adam

$$
\begin{aligned}
m &\leftarrow \beta_1 m + (1-\beta_1) g &&\text{(勾配の平均)}\\
v &\leftarrow \beta_2 v + (1-\beta_2) g^2 &&\text{(勾配の2乗の平均)}\\
\hat m &= \tfrac{m}{1-\beta_1^t},\quad \hat v = \tfrac{v}{1-\beta_2^t} &&\text{(初期のバイアス補正)}\\
\theta &\leftarrow \theta - \eta\, \tfrac{\hat m}{\sqrt{\hat v}+\epsilon}
\end{aligned}
$$

**パラメータごとに学習率を自動で調整**します。勾配がいつも大きいパラメータは歩幅を小さく、まれにしか更新されないパラメータ(まれな単語の埋め込みなど)は歩幅を大きくします。

### AdamW(今の LLM の標準)

Adam に L2 正則化を足すと、正則化の項まで $\sqrt{\hat v}$ で割られてしまい、効き方が歪みます。AdamW は**重みの減衰を勾配の更新から切り離して**直接適用します。

$$\theta \leftarrow \theta - \eta\left(\frac{\hat m}{\sqrt{\hat v}+\epsilon} + \lambda\theta\right)$$

**メモリの注意**:Adam は1パラメータあたり $m, v$ の2つの状態を持ちます。7B モデルをフルファインチューニングすると、fp32 の状態だけで $7\text{B}\times 2\times 4\text{バイト} = 56\text{GB}$ 必要です。これが第13回の **LoRA が必要になる理由**です。

### 学習率スケジュール

LLM では「**ウォームアップ → コサイン減衰**」が定番です。

```python
import math, torch

def lr_lambda(step, warmup=1000, total=100_000, min_ratio=0.1):
    if step < warmup:
        return step / warmup                                   # 線形に増やす
    progress = (step - warmup) / (total - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

model = torch.nn.Linear(10, 10)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

for step in [0, 500, 1000, 50_000, 100_000]:
    print(step, round(lr_lambda(step) * 3e-4, 7))
```

**なぜウォームアップが要るか**:学習の最初は Adam の $v$ の推定がまだ不正確で、大きな学習率だと発散しやすいからです。

---

## 2.8 正則化と学習の安定化

| 手法 | 内容 | 今の LLM での扱い |
|---|---|---|
| **Weight decay** | 重みが大きくなりすぎないように引き戻す | AdamW で $\lambda=0.1$ 程度が定番 |
| **Dropout** | 学習時にランダムにユニットを0にする | 大規模な事前学習では**使わない**ことが多い(データが多いので過学習しにくい)。ファインチューニングでは使うことがある |
| **勾配クリッピング** | 勾配のノルムが閾値を超えたら縮める | ほぼ必須(閾値1.0が定番)。RNN の勾配爆発対策から来ている |
| **LayerNorm / RMSNorm** | 各層の出力を正規化する | Transformer の必須部品(第6回) |
| **残差接続** | $h_{l+1} = h_l + F(h_l)$ | 深いネットで勾配を直接届ける(第6回) |
| **Early stopping** | 検証の損失が悪化したら止める | ファインチューニングで重要 |

```python
# 勾配クリッピング(学習ループの中で毎ステップ実行)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
opt.step(); sched.step(); opt.zero_grad()
```

---

## 2.9 総合コード:法律文書の分野分類 MLP

単語の埋め込みの平均(第1回)を入力に、条文がどの法分野かを分類する最小の例です。

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# --- おもちゃのデータ ---
docs = [
    ("売主 は 買主 に 対し 契約 の 履行 を 請求 する", 0),   # 0: 民法
    ("賃借人 は 賃料 を 支払う 義務 を 負う",          0),
    ("人 を 殺した 者 は 死刑 又は 懲役 に 処する",     1),   # 1: 刑法
    ("他人 の 財物 を 窃取 した 者 は 窃盗 の 罪",      1),
    ("株式会社 は 取締役 会 を 置く こと が できる",     2),   # 2: 会社法
    ("株主 総会 は 取締役 を 選任 する",               2),
]
vocab = {w: i for i, w in enumerate(sorted({w for d, _ in docs for w in d.split()}))}
def encode(s): return torch.tensor([vocab[w] for w in s.split() if w in vocab])

class AvgMLP(nn.Module):
    def __init__(self, V, d=32, h=64, k=3, p_drop=0.1):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, k)
        self.drop = nn.Dropout(p_drop)
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity='relu')

    def forward(self, ids_list):
        x = torch.stack([self.emb(ids).mean(0) for ids in ids_list])  # (B, d)
        h = self.drop(F.relu(self.fc1(x)))
        return self.fc2(h)                                            # logits (B, k)

model = AvgMLP(len(vocab))
opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)

X = [encode(d) for d, _ in docs]
Y = torch.tensor([y for _, y in docs])

for epoch in range(200):
    model.train()
    loss = F.cross_entropy(model(X), Y)   # softmax + CE を一度に(数値的に安定)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if epoch % 50 == 0:
        print(f"epoch {epoch:3d}  loss {loss.item():.4f}")

model.eval()
test = "取締役 は 株主 総会 で 選任 する"
pred = model([encode(test)]).argmax(-1).item()
print(test, "→", ["民法", "刑法", "会社法"][pred])
```

**ポイント**
- `F.cross_entropy` は logits を受け取り、内部で `log_softmax` を使います。自分で `softmax` してから `log` を取ると、確率が0に近いときに数値が不安定になります。
- `model.train()` / `model.eval()` で Dropout の動作が切り替わります。推論時に `eval()` を忘れるのはよくあるバグです。

---

## 2.10 2015年から変わったこと・変わっていないこと

| 変わっていない | 変わった |
|---|---|
| 連鎖律と行列微分 | 手で微分せず autograd に任せる |
| クロスエントロピー損失 | 活性化関数:tanh → ReLU → GELU → SwiGLU |
| 初期化の考え方(分散を保つ) | 最適化:SGD/AdaGrad → AdamW + ウォームアップ + コサイン減衰 |
| 勾配の消失・爆発の問題 | 正規化:BatchNorm → LayerNorm → RMSNorm |
| | 計算精度:fp32 → bf16 の混合精度 |

---

## 2.11 まとめ

- 行列微分は「線形層」「要素ごとの活性化」「softmax+CE」「バッチ」の4つの形で十分。迷ったら **shape を合わせる**。
- softmax + クロスエントロピーの勾配は $\hat y - y$。LLM の学習でも同じ。
- 初期化は「層を通っても分散を保つ」ことが目的。
- 今の標準は **AdamW + ウォームアップ + コサイン減衰 + 勾配クリッピング**。
- Adam のメモリ消費(パラメータの2倍の状態)が、LoRA が必要になる理由の一つ。

---

## 確認問題

**基礎**
1. 活性化関数を取り除いた10層の MLP は、何層のネットワークと同じ表現力になりますか？ 理由も説明してください。
2. Adam が、まれな単語の埋め込みの学習に SGD より有利なのはなぜですか？

**導出**
3. $z = Wx$($W\in\mathbb{R}^{m\times n}$)で、$\frac{\partial L}{\partial W} = \delta x^\top$ になることを、成分 $\frac{\partial L}{\partial W_{ij}}$ を計算して示してください。
4. sigmoid の微分 $\sigma'(z) = \sigma(z)(1-\sigma(z))$ の最大値はいくつですか？ これが10層重なると、勾配はどうなりますか？

**応用(法律)**
5. 法律の判例データ(1万件)で 7B モデルをフルファインチューニングしたところ、学習の損失は下がり続けたのに、検証の損失は途中から上がり始めました。何が起きていて、2.8 の表のどの手法で対処できますか？

**コード**
6. 2.9 のコードで `nn.init.kaiming_normal_` を `nn.init.normal_(self.fc1.weight, 0, 5.0)` に変えると、学習の損失はどうなるか予想し、実際に動かして確かめてください。
