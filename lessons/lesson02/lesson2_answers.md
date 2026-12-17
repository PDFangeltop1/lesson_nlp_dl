# 第2回 確認問題:回答と解説

---

## 基礎1:活性化関数を取り除いた10層の MLP は、何層のネットワークと同じ表現力になるか

### あなたの回答
> 1層のネットワークと同じ表現力。多層の活性化関数なしのネットワークはパラメーター行列を層の数だけ別のパラメーター行列をかけたもので、何回線形変換しても、結局同じです。

### 評価:正解

「線形変換を何回重ねても、1回の線形変換になる」という核心を正しく押さえています。2点補足します。

**1. バイアスがあっても結論は同じ**

$W_2(W_1x+b_1)+b_2 = (W_2W_1)x + (W_2b_1+b_2) = W'x+b'$ となり、アフィン変換を重ねてもアフィン変換のままです。

**2. 正確には「1層と同じか、それ以下」**

途中に幅の狭い層があると、合成した行列のランクはその幅で頭打ちになります。

$$\text{rank}(W_2W_1) \le \min(\text{rank}(W_1), \text{rank}(W_2))$$

たとえば 1000→8→1000 の2層なら、$W'$ は1000×1000の行列ですが、ランクは最大8です。

> **今につながる点**:この「細い行列を2つ掛けてランクの低い行列を作る」という性質を逆に**利用**しているのが **LoRA**(第13回)です。$\Delta W = BA$($B$:d×r、$A$:r×d、r≪d)とすることで、少ないパラメータで重みの更新を表します。

```python
import torch
torch.manual_seed(0)

# 活性化関数なしの10層(バイアスあり)
layers = [torch.nn.Linear(16, 16) for _ in range(10)]
x = torch.randn(5, 16)

out = x
for l in layers:
    out = l(out)

# 1層にまとめる:W' = W10...W1, b' を順に合成
W = torch.eye(16); b = torch.zeros(16)
for l in layers:
    W = l.weight @ W
    b = l.weight @ b + l.bias
print("1層と一致:", torch.allclose(out, x @ W.T + b, atol=1e-5))   # True

# ランクの頭打ち:1000→8→1000
A = torch.randn(8, 1000); B = torch.randn(1000, 8)
print("rank(BA) =", torch.linalg.matrix_rank(B @ A).item())       # 8
```

---

## 基礎2:Adam が、まれな単語の埋め込みの学習に SGD より有利なのはなぜか

### あなたの回答
> 学習率をパラメーターごとに調整し、数式的には勾配が大きいパラメーターの学習幅が小さくなる。

### 評価:半分正解(「まれな単語」との結びつけが不足)

仕組みの説明は合っています。ただ、問題は「まれな単語の埋め込みでなぜ有利か」なので、この仕組みとまれな単語を結びつける説明が必要です。

### まれな単語に何が起きているか

埋め込み層では、**その単語がバッチに出てきたときだけ**、その単語の行に勾配が流れます。

| | 頻出語「の」 | まれな語「瑕疵」 |
|---|---|---|
| 勾配が来る頻度 | ほぼ毎ステップ | 1000ステップに1回程度 |
| Adam の $v$(勾配の2乗の移動平均) | 大きい | **ほとんどのステップで勾配が0なので、とても小さい** |
| 実際の歩幅 $\eta\,\hat m/\sqrt{\hat v}$ | 小さい | **大きい** |

- **SGD**:歩幅は全パラメータ一律に $\eta\, g$。まれな語は更新回数が少なく、1回の歩幅も頻出語と同じなので、学習が進まない。
- **Adam**:まれな語は $\sqrt{\hat v}$ が小さいので、たまに来た勾配で**大きく動く**。更新回数の少なさを1回あたりの歩幅で補う。

答えの核心は「**勾配がめったに来ないパラメータは歩幅が大きい**」こと。

> **法律LLMでの意味**:「瑕疵」「善意無過失」「遡及」などの専門用語は一般コーパスではまれ。Adam 系の最適化はこうした語の学習を助ける。

### コードで確かめる

```python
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
# 実測(torch 2.8.0, CPU):
# SGD : の 1.0  瑕疵 0.183  ← まれな語の学習が進んでいない
# Adam: の 1.0  瑕疵 0.681  ← 同じ更新回数で約3.7倍進む
```

※ 当初「Adam は 0.9 以上」と予想していたが、実測は 0.681。目標の1には届かないが、SGD との差ははっきり出る。

---

## 導出3:$z = Wx$ で $\frac{\partial L}{\partial W} = \delta x^\top$ を成分計算で示せ

### あなたの回答
> (解答例を依頼)

### 解答

$W\in\mathbb{R}^{m\times n}$、$x\in\mathbb{R}^n$、$z\in\mathbb{R}^m$、$\delta = \frac{\partial L}{\partial z}\in\mathbb{R}^m$ とする。

**ステップ1:$z$ を成分で書く**

$$z_k = \sum_{j=1}^{n} W_{kj}\, x_j \quad (k=1,\dots,m)$$

**ステップ2:$W_{ij}$ が影響する $z_k$ を調べる**

$W_{ij}$ が出てくるのは $z_i$ の式だけ($i$ 行目の重みは $i$ 番目の出力にしか使われない)。

$$\frac{\partial z_k}{\partial W_{ij}} = \begin{cases} x_j & (k=i) \\ 0 & (k\ne i)\end{cases}$$

**ステップ3:連鎖律を使う**

$$\frac{\partial L}{\partial W_{ij}} = \sum_{k=1}^{m} \frac{\partial L}{\partial z_k}\frac{\partial z_k}{\partial W_{ij}} = \delta_i\, x_j$$

**ステップ4:行列の形に戻す**

$(i,j)$ 成分が $\delta_i x_j$ である $m\times n$ 行列は、外積 $\delta x^\top$ そのもの。

$$\frac{\partial L}{\partial W} = \begin{pmatrix}\delta_1x_1 & \cdots & \delta_1x_n\\ \vdots & & \vdots\\ \delta_mx_1 & \cdots & \delta_mx_n\end{pmatrix} = \delta\, x^\top \qquad \blacksquare$$

### 直感

- 重み $W_{ij}$ は「入力 $x_j$ から出力 $z_i$ への配線」。
- その配線の勾配は、**出力側の誤差 $\delta_i$ × 入力側の値 $x_j$**。
- 入力が0の配線は、誤差がいくら大きくても更新されない(例:ReLU で0になったユニットの先の重み)。

### 同じ方法で $\frac{\partial L}{\partial x}$ も出せる

$\frac{\partial L}{\partial x_j} = \sum_k \delta_k W_{kj} = (W^\top\delta)_j$ なので $\frac{\partial L}{\partial x} = W^\top\delta$。

```python
import torch
torch.manual_seed(0)
m, n = 3, 4
W = torch.randn(m, n, requires_grad=True)
x = torch.randn(n, requires_grad=True)

z = W @ x
L = (z ** 2).sum()          # 任意の損失
L.backward()

delta = 2 * z.detach()      # dL/dz
print(torch.allclose(W.grad, torch.outer(delta, x.detach())))  # True: δ xᵀ
print(torch.allclose(x.grad, W.detach().T @ delta))            # True: Wᵀ δ

# 成分を1つ確認:dL/dW[1,2] = δ_1 * x_2
print(W.grad[1, 2].item(), (delta[1] * x[2]).item())
```

---

## 導出4:sigmoid の微分の最大値はいくつか。10層重なると勾配はどうなるか

### あなたの回答
> (解答例を依頼)

### 解答

#### (1) 最大値は $\frac{1}{4}$

$s = \sigma(z) \in (0,1)$ と置くと $\sigma'(z) = s(1-s)$。平方完成すると

$$s(1-s) = -\left(s-\tfrac12\right)^2 + \tfrac14$$

$s=\frac12$、つまり $z=0$ のときに最大で、$\max_z \sigma'(z) = \frac{1}{4}$。

**参考:$\sigma'(z) = \sigma(z)(1-\sigma(z))$ の導出**

$$\sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2} = \underbrace{\frac{1}{1+e^{-z}}}_{\sigma(z)}\cdot\underbrace{\frac{e^{-z}}{1+e^{-z}}}_{1-\sigma(z)}$$

#### (2) 10層重なると、勾配は最大でも約100万分の1

逆伝播では各層で $\delta \odot \sigma'(z)$ が掛かる。活性化関数の部分だけを見ると

$$\left|\frac{\partial L}{\partial h_1}\right| \;\lesssim\; \left(\tfrac14\right)^{10}\left|\frac{\partial L}{\partial h_{10}}\right| \approx 9.5\times10^{-7}\,\left|\frac{\partial L}{\partial h_{10}}\right|$$

これは全層で $z=0$ という最も良い場合。飽和すると(例:$z=5$ で $\sigma'\approx 0.0066$)さらに急速に0に近づく。入力に近い層に勾配が届かず学習が止まる。これが**勾配消失**。

### 何につながるか

| 対策 | 理由 |
|---|---|
| **ReLU** | 正の領域で微分が**1**なので縮まない |
| **初期化(Xavier/He)** | $z$ を0付近に保ち、飽和を防ぐ |
| **残差接続** $h+F(h)$ | 微分に必ず「+1」の経路ができる(第6回) |
| **LSTM のゲート** | 時間方向の勾配消失への対策(第3回) |

> **第3回への予告**:RNN では「時間ステップ」で同じ掛け算が繰り返される。100単語前の情報が届かないのは $(\text{1未満})^{100}$ が原因。

### コードで確かめる

```python
import torch

# (1) σ'(z) の最大値
z = torch.linspace(-10, 10, 10001, requires_grad=True)
torch.sigmoid(z).sum().backward()
i = z.grad.argmax()
print("max σ' =", z.grad.max().item(), " at z =", round(z[i].item(), 3))   # 0.25 at z=0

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
```

実測(torch 2.8.0, CPU):

```
max σ' = 0.25  at z = -0.0
sigmoid  第1層: 1.22e-08   第10層: 3.81e+00   比: 3.19e-09
relu     第1層: 1.32e-03   第10層: 6.55e-01   比: 2.02e-03
```

sigmoid では第1層の勾配が第10層の **約30億分の1**。$(1/4)^{10}\approx 10^{-6}$ よりさらに小さいのは、PyTorch の既定の初期化では重みも小さく、層ごとにさらに縮むため。ReLU でも差はある(約500分の1)が、sigmoid より6桁ましである。

---

## 応用5:判例1万件で 7B モデルをフルファインチューニング。学習の損失は下がり続けたが、検証の損失は途中から上昇。何が起きていて、どう対処するか

### あなたの回答
> 学習データにoverfitしてしまった。early stopの手法を使う。

### 評価:正解

過学習の判断も、Early stopping の選択も適切。実務で最初に入れる対策もこれ。

### なぜ過学習が起きやすいか

7Bモデルのパラメータは70億個、判例1万件はトークン数で数千万程度。**パラメータがデータに対して圧倒的に多い**ので、「理解」より「丸暗記」の方が簡単になる。

### Early stopping 以外の対策

| 対策 | 効き方 | 7B × 1万件での優先度 |
|---|---|---|
| **Early stopping** | 検証の損失が最小のチェックポイントを採用 | ◎ 必須 |
| **LoRA(第13回)** | 更新するパラメータを0.1〜1%に絞る | ◎ 実務の主流 |
| **学習率を下げる・エポック数を減らす** | LLM のファインチューニングは1〜3エポックが目安 | ◎ |
| **Weight decay** | 重みが元の値から大きく離れるのを抑える | ○ |
| **Dropout** | ファインチューニングでは 0.05〜0.1 程度 | ○ |
| **データを増やす・多様化する** | 判例の種類を広げる、言い換えで水増し | ○ コストがかかる |
| **一般データを混ぜる** | 「**破滅的忘却**」も同時に防ぐ | ○ |

### 注意:検証の損失だけを信じない

損失と実際の回答品質はずれることがある。法律LLMでは「条文の引用が正しいか」「結論が判例と合っているか」などの**タスク評価**でチェックポイントを選ぶのが理想(第16回)。

### コード:Early stopping の実装

```python
import copy, torch

def train_with_early_stopping(model, opt, train_loader, val_loader, loss_fn,
                              max_epochs=20, patience=2):
    best_val, best_state, bad = float("inf"), None, 0
    for epoch in range(max_epochs):
        model.train()
        for x, y in train_loader:
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val = sum(loss_fn(model(x), y).item() for x, y in val_loader) / len(val_loader)
        print(f"epoch {epoch}  val_loss {val:.4f}")

        if val < best_val - 1e-4:              # 改善した
            best_val, bad = val, 0
            best_state = copy.deepcopy(model.state_dict())
        else:                                  # 改善しなかった
            bad += 1
            if bad >= patience:
                print(f"early stop at epoch {epoch}(best val {best_val:.4f})")
                break

    model.load_state_dict(best_state)          # 最良のチェックポイントに戻す
    return model
```

Hugging Face の `Trainer` なら `EarlyStoppingCallback(early_stopping_patience=2)` と `load_best_model_at_end=True` で同じことができる。

---

## コード6:2.9 のコードで初期化を `nn.init.normal_(self.fc1.weight, 0, 5.0)` に変えると、学習の損失はどうなるか

### あなたの回答
> (解答例を依頼)

### 解答(当初の予想 → 実測で一部修正)

結論:**最初の損失が高く、序盤が不安定になるが、最終的には学習できる可能性が高い。**

#### 1. 最初の損失が大きくなる

- 入力(埋め込みの平均、約8語)の標準偏差 ≈ 0.35
- fc1 出力の標準偏差 ≈ $\sqrt{32}\times 5.0\times 0.35 \approx 10$(He 初期化なら ≈ 0.5、**約20倍**)
- logits が大きくなり、「自信満々に間違える」状態から始まる。損失は $\ln 3 \approx 1.1$ を大きく超え、数〜十程度と予想。

#### 2. それでも最終的には学習できる可能性が高い

- 層が浅い(2層)ので、20層のような爆発は起きない。
- AdamW は歩幅が勾配の大きさに左右されにくい。
- データが6件なので丸暗記できる。

#### 3. 副作用

- 序盤の損失が大きく揺れる。
- fc1 の重みが大きすぎて相対的にほとんど動かない($0.01/5 = 0.2\%$)。埋め込みと fc2 が帳尻を合わせ、汎化が悪くなる可能性。

#### 教訓

浅いネットと Adam なら初期化が悪くても何とかなることがある。**深くなるほど初期化の悪さは致命的**になる。LLM では初期化と正規化(第6回)が学習の成否を分ける。

### 確かめるコード

```python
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
```

### 実測結果(torch 2.8.0, CPU)

```
[He      ] fc1出力の標準偏差: 0.50
   epoch   0  loss 1.1597
   epoch  10  loss 0.1659
   epoch  50  loss 0.0001
   epoch 200  loss 0.0000
[N(0,5^2)] fc1出力の標準偏差: 9.58
   epoch   0  loss 5.2757
   epoch  10  loss 0.0015
   epoch  50  loss 0.0000
   epoch 200  loss 0.0000
```

### 予想との答え合わせ

| 予想 | 実測 | 判定 |
|---|---|---|
| fc1 出力の標準偏差 ≈10(He は ≈0.5) | 9.58(He は 0.50) | ✓ |
| 最初の損失は 1.1 を大きく超える | 5.28 | ✓ |
| 序盤が不安定になる | **むしろ He より速く損失が下がった**(epoch 10 で 0.0015) | ✗ |
| 最終的には学習できる | epoch 50 で 0 | ✓ |

**なぜ速く下がったか**:隠れ層の値が大きいので、fc2 を少し動かすだけで logits が大きく変わり、6件を見分ける境界がすぐに作れる。データ6件の丸暗記なら、これは「速い」方向に働く。

**ただし良い初期化という意味ではない**。損失がすぐ0になるのは、logits が極端に大きく「自信過剰」なモデルになっている証拠でもある。未知の文に対しても極端な確率を出しやすく、汎化や確率の信頼度(キャリブレーション)は悪くなりやすい。また層が深ければ、2.6 で見たように爆発につながる。
