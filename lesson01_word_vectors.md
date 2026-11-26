# 第1回:Word Vectors

## 1.1 なぜ「単語をベクトルにする」のか

古いやり方は **one-hot 表現**でした。語彙が5万語なら、1単語は5万次元のベクトルで、1か所だけが1になります。

- 「契約」= [0,0,1,0,…]、「合意」= [0,1,0,0,…]
- 2つの内積は **0** になります。意味が近くても、モデルにはまったく別のものに見えます。

これに対して**密なベクトル**(100〜1000次元程度)を学習すれば、意味が近い単語ほどベクトルも近くなります。これが出発点です。

**分布仮説**(Firth 1957):*"You shall know a word by the company it keeps."*
「瑕疵」の周りには「担保」「責任」「契約不適合」「物件」がよく出てきます。周辺の単語のパターンが似ている単語は、意味も似ていると考えます。

## 1.2 word2vec(Skip-gram)

**目的**:中心語から、窓の中にある周辺語を予測します。

例文:「売主 は 目的物 の **瑕疵** について 責任 を 負う」(窓幅2)
→ 中心語「瑕疵」に対して、周辺語は「目的物」「の」「について」「責任」です。

各単語に**2つのベクトル**を持たせます。中心語として使うときの $v_w$ と、周辺語として使うときの $u_w$ です。

$$P(o \mid c) = \frac{\exp(u_o^\top v_c)}{\sum_{w \in V} \exp(u_w^\top v_c)}$$

**損失**(コーパス全体の負の対数尤度):

$$J(\theta) = -\frac{1}{T}\sum_{t=1}^{T}\sum_{-m \le j \le m,\, j\ne 0} \log P(w_{t+j} \mid w_t)$$

### 勾配の導出(cs224d の課題の定番)

$\log P(o \mid c) = u_o^\top v_c - \log \sum_w \exp(u_w^\top v_c)$ を $v_c$ で微分します。

$$\frac{\partial}{\partial v_c}\log P(o\mid c) = u_o - \sum_{w} P(w \mid c)\, u_w$$

意味は「**実際の周辺語のベクトル − モデルが予想した周辺語ベクトルの期待値**」です。予測が正解に近づくほど勾配は0に近づきます。この「観測 − 期待」という形は、softmax 系の勾配すべてに共通する、とても大事なパターンです。後で出てくる Transformer の出力層でも同じ形になります。

## 1.3 Negative Sampling:分母の計算をやめる

問題は分母 $\sum_{w\in V}$ が語彙全体(数万〜数十万語)にわたることです。1ステップごとにこれを計算するのは重すぎます。

そこで問題を言い換えます。「多クラス分類」ではなく、「**このペアは本物か、偽物か**」という二値分類にします。

$$J_{\text{neg}} = -\log \sigma(u_o^\top v_c) - \sum_{k=1}^{K} \log \sigma(-u_{k}^\top v_c)$$

- 第1項:本物のペア(瑕疵, 責任)のスコアを上げます。
- 第2項:ランダムに選んだ $K$ 個(5〜20個)の偽物のペア(瑕疵, 天気)のスコアを下げます。
- 偽物の単語は、**出現頻度の3/4乗**に比例した確率で選びます。頻出語を少し抑え、まれな語を少し増やすためです。

計算量は $|V|$ に比例していたのが $K$ に比例するようになり、数千倍速くなります。

> **今につながる点**:「正例を近づけ、負例を遠ざける」という考え方は、現在の**対照学習**(Contrastive Learning)の源流です。第14回で扱うRAG用の埋め込みモデル(文の埋め込み)は、まさにこの方法で学習されています。

### 実装上の工夫

- **頻出語のサブサンプリング**:「の」「は」「を」のような語は確率的に捨てます。
- 最終的な単語ベクトルには、$v_w$ を使うか $(u_w+v_w)/2$ を使うことが多いです。

## 1.4 GloVe:「数える」方法と「予測する」方法の統合

word2vec はコーパスを少しずつ走査して学習するので、全体の統計を直接は使いません。一方、古い LSA は共起行列を SVD で分解しますが、頻度の扱いが下手でした。

GloVe(2014)は共起行列 $X_{ij}$(単語 $i$ の近くに $j$ が出た回数)を使って、次を最小化します。

$$J = \sum_{i,j} f(X_{ij})\left(w_i^\top \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij}\right)^2$$

- **内積で共起回数の対数を近似する**のが核心です。
- $f(x)$ は重み関数で、頻出しすぎるペアの影響を抑え、$X_{ij}=0$ のペアは無視します。

**なぜ対数か**:共起確率の**比**に意味が出るからです。
$P(\text{担保}\mid\text{瑕疵}) / P(\text{担保}\mid\text{天気})$ は大きく、$P(\text{の}\mid\text{瑕疵}) / P(\text{の}\mid\text{天気})$ は1に近くなります。対数を取ると比が差になり、ベクトルの引き算として表せます。これが、次に説明するアナロジーが成り立つ理由です。

## 1.5 評価方法

| 種類 | 内容 | 例 |
|---|---|---|
| **内的評価** | 単語ベクトルそのものを測る | アナロジー:king − man + woman ≈ queen、類似度の人手スコアとの相関 |
| **外的評価** | 実際のタスクに使って性能を測る | 固有表現抽出、分類の精度 |

法律での例を挙げると、「原告 − 訴える + 訴えられる ≈ 被告」が成り立つかどうかです。

**注意点**:内的評価が良くても、外的評価(実務)で効くとは限りません。これは第16回で扱う「LLMのベンチマークのスコアと実務での品質がずれる」問題と同じ構造で、2026年版の講義でも大きなテーマになっています。

## 1.6 静的埋め込みの限界

1. **多義性**:「譲渡」「善意」が典型です。法律での「善意」は「知らないこと」の意味で、日常語の意味とは別ですが、ベクトルは1つしか持てません。
2. **未知語**:語彙にない単語(新しい法令名や造語)を扱えません。第19回のサブワード分割で解決します。
3. **語順や文の構造を表せない**:単語を足し合わせるだけでは、「AがBを訴えた」と「BがAを訴えた」の区別がつきません。

これらを解決するのが、文脈ごとに埋め込みを作る **ELMo → BERT → GPT** の流れです。第8回で扱います。

## 1.7 コード:word2vec(Skip-gram + Negative Sampling)の最小実装

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SkipGramNS(nn.Module):
    def __init__(self, vocab_size, dim=100):
        super().__init__()
        self.v = nn.Embedding(vocab_size, dim)   # 中心語用
        self.u = nn.Embedding(vocab_size, dim)   # 周辺語用
        nn.init.uniform_(self.v.weight, -0.5/dim, 0.5/dim)
        nn.init.zeros_(self.u.weight)

    def forward(self, center, context, negatives):
        # center: (B,), context: (B,), negatives: (B, K)
        vc = self.v(center)                       # (B, d)
        uo = self.u(context)                      # (B, d)
        uk = self.u(negatives)                    # (B, K, d)

        pos = F.logsigmoid((uo * vc).sum(-1))                         # (B,)
        neg = F.logsigmoid(-torch.bmm(uk, vc.unsqueeze(-1)).squeeze(-1)).sum(-1)  # (B,)
        return -(pos + neg).mean()

# 負例を選ぶ分布:出現頻度の3/4乗
def make_noise_dist(counts):
    p = torch.tensor(counts, dtype=torch.float) ** 0.75
    return p / p.sum()

# 学習ループ(概略)
# noise = make_noise_dist(word_counts)
# negs = torch.multinomial(noise, B*K, replacement=True).view(B, K)
# loss = model(center, context, negs); loss.backward(); opt.step()
```

**実務では**、日本語の法律コーパスで試すなら、Sudachi や MeCab で分かち書きしてから `gensim.models.Word2Vec(sentences, sg=1, negative=10, vector_size=200)` を使うのが手軽です。e-Gov法令データや裁判所の判例を学習させて `most_similar("瑕疵")` を見ると、直感がつかめます。

## 1.8 まとめ

- 分布仮説に基づき、周辺語を予測することで意味のベクトルが学習されます。
- softmax の勾配は「観測 − 期待」の形になります。
- Negative Sampling は「正例を近づけ、負例を遠ざける」対照学習で、今の埋め込みモデルにつながっています。
- 静的埋め込みは多義性・未知語・語順に弱く、それが文脈埋め込み(BERT/GPT)への動機になりました。

---

## 確認問題

**基礎**
1. one-hot 表現で「契約」と「合意」の類似度が0になるのはなぜですか？
2. Negative Sampling で、負例を一様分布ではなく頻度の3/4乗で選ぶのはなぜですか？

**導出**
3. $J_{\text{neg}}$ を $v_c$ で微分してください。ヒント:$\frac{d}{dx}\log\sigma(x) = 1-\sigma(x)$。

**応用(法律)**
4. 法律コーパスで学習した word2vec で、「善意」の近くに来そうな単語を予想してください。一般のコーパスで学習した場合とどう変わると思いますか？
5. RAG で条文を検索するとき、word2vec の平均ベクトルで文の類似度を測ると何が困りますか？(1.6 を参照)
