# 第4回:Seq2seq と Attention の誕生

> 区分:復習から次の段階へ(CS224N の旧版で扱っていた機械翻訳・Seq2seq・Attention。2026年版では Week 2〜3 の Transformer の前提知識)
> 目標:Encoder-Decoder の「情報のボトルネック」を理解し、Attention がそれをどう解決したかを、数式・実験・可視化で確かめる。最後に、Attention を「Query・Key・Value」の言葉で言い換え、第5回の Self-Attention につなげる。
>
> サンプルコードは `code/lecture/lesson4_seq2seq_attention.py` に保存済みで、実際に実行した出力を載せています(torch 2.8.0, Mac CPU、約3分)。

---

## 4.1 Seq2seq とは:系列を別の系列に変換する

**Sequence-to-sequence(Seq2seq)**は、入力の系列 $x_1,\dots,x_S$ を、長さの異なる出力の系列 $y_1,\dots,y_T$ に変換するモデルです。

| タスク | 入力 | 出力 |
|---|---|---|
| 機械翻訳 | 日本語の契約書 | 英語の契約書 |
| 要約 | 判決文の全文 | 判決要旨 |
| 質問応答 | 質問 + 条文 | 回答 |
| 表記の正規化 | 「第四百十五条」 | 「415条」 |

> **2026年の位置づけ**:今の LLM は、これらすべてを「入力を文脈として、出力を言語モデルで続けて生成する」形(デコーダのみ)で解いています。それでも、**エンコーダ・デコーダ・Attention という部品と考え方**は、そのまま Transformer に受け継がれています。

---

## 4.2 Encoder-Decoder と情報のボトルネック

### 構造

$$
\begin{aligned}
\textbf{Encoder:}\quad & h_s = \mathrm{RNN}_{enc}(h_{s-1}, x_s), \quad s=1,\dots,S \\
& c = h_S \quad\text{(入力全体を1本のベクトルに要約)} \\
\textbf{Decoder:}\quad & s_0 = c,\quad s_t = \mathrm{RNN}_{dec}(s_{t-1}, y_{t-1}) \\
& P(y_t \mid y_{<t}, x) = \mathrm{softmax}(W s_t)
\end{aligned}
$$

デコーダは、**入力を条件とした言語モデル**(条件付き言語モデル)です。

$$P(y \mid x) = \prod_{t=1}^{T} P(y_t \mid y_{<t}, x)$$

### 問題:情報のボトルネック

入力がどんなに長くても、デコーダが受け取れるのは**固定サイズのベクトル $c = h_S$ 1本だけ**です。

- 判決文の全文(数万文字)を、例えば512次元のベクトル1本に詰め込むことになります。
- しかも第3回で見たように、RNN では最初の方の情報ほど $h_S$ に残りにくいです。
- 実際、Attention 以前の機械翻訳では、**文が長くなるほど翻訳品質が急落する**ことが知られていました(Cho et al., 2014)。

---

## 4.3 Attention:必要なときに、必要な場所を見に行く

### アイデア

最後の $h_S$ だけでなく、**エンコーダの全時刻の状態 $h_1,\dots,h_S$ を保存**しておき、デコーダが1語を出力するたびに「**今どこを見るべきか**」を計算して、そこから情報を取ってきます。

人間の翻訳者も、文全体を一度覚えてから訳すのではなく、**訳している箇所の原文を見ながら**訳します。

### 数式(Luong et al., 2015 の形)

デコーダの時刻 $t$ の状態を $s_t$ とします。

$$
\begin{aligned}
e_{t,i} &= \mathrm{score}(s_t, h_i) && \text{① 各入力位置との関連度(スコア)}\\
\alpha_{t,i} &= \frac{\exp(e_{t,i})}{\sum_{j=1}^{S}\exp(e_{t,j})} && \text{② softmax で重みにする(合計1)}\\
c_t &= \sum_{i=1}^{S}\alpha_{t,i}\, h_i && \text{③ 重み付き平均 = 文脈ベクトル}\\
\tilde{s}_t &= \tanh\!\big(W_c[s_t; c_t]\big),\quad P(y_t\mid\cdot) = \mathrm{softmax}(W\tilde{s}_t) && \text{④ 出力に使う}
\end{aligned}
$$

### スコア関数の種類

| 名前 | 式 | 備考 |
|---|---|---|
| **内積(dot)** | $s_t^\top h_i$ | パラメータなし。最も単純 |
| 一般(general / bilinear) | $s_t^\top W h_i$ | $s_t$ と $h_i$ の次元が違っても使える |
| 加法(additive, Bahdanau 2015) | $v^\top\tanh(W_1 s_t + W_2 h_i)$ | 最初に提案された形 |
| **スケール付き内積** | $\frac{s_t^\top h_i}{\sqrt{d}}$ | **Transformer で採用**(第5回で理由を説明) |

### Attention で何が解決されたか

| 問題 | Attention による解決 |
|---|---|
| 情報のボトルネック | 毎ステップ、入力の**全位置**から直接情報を取れる |
| 勾配消失 | 出力から各入力位置へ**近道**ができ、勾配が直接届く |
| 解釈しにくい | $\alpha_{t,i}$ を見れば「どこを見て出力したか」が分かる(**アライメント**) |

---

## 4.4 Attention を Query・Key・Value で言い換える

Attention は、RNN や翻訳に限らない一般的な操作として書き直せます。

$$\mathrm{Attention}(q, K, V) = \sum_i \mathrm{softmax}_i\big(\mathrm{score}(q, k_i)\big)\, v_i$$

| 役割 | 意味 | 4.3 での対応 |
|---|---|---|
| **Query** $q$ | 「何を探しているか」 | デコーダの状態 $s_t$ |
| **Key** $k_i$ | 「各要素の見出し(検索の手がかり)」 | エンコーダの状態 $h_i$ |
| **Value** $v_i$ | 「各要素の中身(取り出す情報)」 | エンコーダの状態 $h_i$(Key と同じものを使っている) |

**データベースの検索の「柔らかい」版**と考えると分かりやすいです。

- 通常の検索:Query に**完全に一致する Key** の Value を1つ返す。
- Attention:Query と**似ている度合いに応じて**、すべての Value を重み付きで混ぜて返す。微分できるので学習できる。

> **法律の例え**:「契約解除の要件は？」(Query)と聞かれたとき、六法の各条文の見出し(Key)と照らし合わせ、関連の強い条文の本文(Value)を重点的に読んでまとめる。これは **RAG(第14回)と同じ構造**です。RAG は「文書単位の Attention」と見ることもできます。

### 第5回への橋渡し

4.3 では、Query はデコーダ、Key と Value はエンコーダから来ていました(**Cross-Attention**)。では、**Query・Key・Value をすべて同じ系列から作ったら**どうなるでしょうか。

→ 各単語が、同じ文の他のすべての単語を見に行けるようになります。これが **Self-Attention** で、RNN をまったく使わずに文脈を扱えます。第5回のテーマです。

---

## 4.5 学習とデコーディング

### 学習

正解の出力系列に対するクロスエントロピーで学習します(Teacher forcing)。

$$L = -\sum_{t=1}^{T}\log P(y_t^{*} \mid y_{<t}^{*}, x)$$

### デコーディング(推論)

| 方法 | 内容 | 特徴 |
|---|---|---|
| **Greedy** | 毎ステップ最も確率の高いトークンを選ぶ | 速い。一度間違えると戻れない |
| **Beam search** | 上位 $k$ 個の候補系列を同時に保持して探索する | 翻訳・要約で長く標準だった。$k=4\sim10$ 程度 |
| **サンプリング** | 確率分布からランダムに選ぶ(温度、top-p) | 多様な出力。今のチャット型 LLM の主流(第9回) |

**Beam search の注意点**:確率の積は長い系列ほど小さくなるので、そのままでは**短い出力を好んでしまいます**。長さで正規化したスコア $\frac{1}{T^\alpha}\log P(y\mid x)$ を使うのが一般的です。

### 評価指標

| 指標 | 内容 | 主な用途 |
|---|---|---|
| **BLEU** | 正解訳との n-gram の一致率(精度寄り)+ 短すぎる出力へのペナルティ | 機械翻訳 |
| **ROUGE** | 正解との n-gram の一致率(再現率寄り) | 要約 |

> **法律での限界**:「損害賠償を請求することが**できる**」と「**できない**」は、n-gram ではほぼ一致しますが、意味は正反対です。BLEU や ROUGE が高くても、法的に正しいとは限りません。今は LLM を使った評価や、人手による評価が併用されます(第16回)。

---

## 4.6 実験:漢数字の条文番号を算用数字に変換する

条文番号や金額の表記を正規化するタスク(「四百十五」→「415」)で、Attention の有無を比較します。

- **入力**:漢数字(例:「三千二百万五十一」)
- **出力**:算用数字(例:「32000051」)
- 1〜12桁の数をランダムに生成し、桁数ごとに正解率を測ります。
- 入力と出力で長さも並び方も違い、「万」「億」の位取りを理解しないと解けないので、Seq2seq の練習に向いています。

### コード(`code/lecture/lesson4_seq2seq_attention.py`)

```python
"""漢数字(条文番号など)→ 算用数字 の変換を Seq2seq で学習する。
   Attention なし / あり を比較し、Attention の重みを可視化する。"""
import random, time, torch, torch.nn as nn, torch.nn.functional as F
random.seed(0); torch.manual_seed(0)

# ---------- データ:漢数字 ⇔ 算用数字 ----------
D = "〇一二三四五六七八九"
def kanji_under_10000(n):
    s = ""
    for val, unit in [(1000, "千"), (100, "百"), (10, "十")]:
        q, n = divmod(n, val)
        if q: s += ("" if q == 1 else D[q]) + unit
    return s + (D[n] if n else "")
def to_kanji(n):
    oku, rest = divmod(n, 10**8)
    man, rest = divmod(rest, 10**4)
    return ((kanji_under_10000(oku) + "億" if oku else "")
            + (kanji_under_10000(man) + "万" if man else "")
            + kanji_under_10000(rest))

SRC_CH = list("一二三四五六七八九十百千万億")
TGT_CH = list("0123456789")
PAD, BOS, EOS = 0, 1, 2
src_stoi = {c: i + 3 for i, c in enumerate(SRC_CH)}
tgt_stoi = {c: i + 3 for i, c in enumerate(TGT_CH)}
tgt_itos = {i: c for c, i in tgt_stoi.items()}
SV, TV = len(SRC_CH) + 3, len(TGT_CH) + 3

def sample():
    k = random.randint(1, 12)                       # 桁数を一様に選ぶ(短い数も長い数も同じ割合で)
    n = random.randint(10 ** (k - 1), 10 ** k - 1)
    return to_kanji(n), str(n)
def encode(pairs):
    S = max(len(s) for s, _ in pairs) + 1
    T = max(len(t) for _, t in pairs) + 2
    src = torch.full((len(pairs), S), PAD); tgt = torch.full((len(pairs), T), PAD)
    for i, (s, t) in enumerate(pairs):
        ids = [src_stoi[c] for c in s] + [EOS]; src[i, :len(ids)] = torch.tensor(ids)
        ids = [BOS] + [tgt_stoi[c] for c in t] + [EOS]; tgt[i, :len(ids)] = torch.tensor(ids)
    return src, tgt

# ---------- モデル ----------
class Seq2Seq(nn.Module):
    def __init__(self, use_attn, d=64, h=128):
        super().__init__()
        self.use_attn = use_attn
        self.src_emb, self.tgt_emb = nn.Embedding(SV, d, padding_idx=PAD), nn.Embedding(TV, d, padding_idx=PAD)
        self.enc = nn.GRU(d, h, batch_first=True)
        self.dec = nn.GRUCell(d + (h if use_attn else 0), h)
        self.out = nn.Linear(h * (2 if use_attn else 1), TV)

    def encode(self, src):
        mask = src != PAD
        lengths = mask.sum(1)
        # PAD を読ませないように pack する(読ませると最終状態が PAD の数に左右される)
        packed = nn.utils.rnn.pack_padded_sequence(self.src_emb(src), lengths, batch_first=True, enforce_sorted=False)
        H, hT = self.enc(packed)
        H, _ = nn.utils.rnn.pad_packed_sequence(H, batch_first=True, total_length=src.size(1))
        return H, hT[0], mask                           # H: 全時刻のエンコーダ状態 (B,S,h)

    def attend(self, s, H, mask):
        scores = torch.einsum("bh,bsh->bs", s, H)       # 内積スコア(Luong の dot attention)
        scores = scores.masked_fill(~mask, float("-inf"))
        a = scores.softmax(-1)                          # Attention の重み (B,S)
        ctx = torch.einsum("bs,bsh->bh", a, H)          # 文脈ベクトル = 重み付き平均
        return ctx, a

    def step(self, y_prev, s, ctx, H, mask):
        inp = self.tgt_emb(y_prev)
        if self.use_attn: inp = torch.cat([inp, ctx], -1)
        s = self.dec(inp, s)
        if self.use_attn:
            ctx, a = self.attend(s, H, mask)
            logits = self.out(torch.cat([s, ctx], -1))
        else:
            a, logits = None, self.out(s)
        return logits, s, ctx, a

    def forward(self, src, tgt):                        # Teacher forcing
        H, s, mask = self.encode(src)
        ctx = torch.zeros_like(s); logits = []
        for t in range(tgt.size(1) - 1):
            lg, s, ctx, _ = self.step(tgt[:, t], s, ctx, H, mask)
            logits.append(lg)
        return torch.stack(logits, 1)

    @torch.no_grad()
    def greedy(self, src, max_len=14):
        H, s, mask = self.encode(src)
        ctx = torch.zeros_like(s); y = torch.full((src.size(0),), BOS)
        outs, attns = [], []
        for _ in range(max_len):
            lg, s, ctx, a = self.step(y, s, ctx, H, mask)
            y = lg.argmax(-1); outs.append(y); attns.append(a)
        return torch.stack(outs, 1), attns

def decode(ids):
    s = ""
    for i in ids.tolist():
        if i == EOS: break
        s += tgt_itos.get(i, "?")
    return s

# ---------- 学習と評価 ----------
test = [sample() for _ in range(1000)]
test_src, _ = encode(test)
results = {}
for use_attn in [False, True]:
    torch.manual_seed(0); random.seed(0)
    model = Seq2Seq(use_attn)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    t0 = time.perf_counter()
    for step in range(4001):
        src, tgt = encode([sample() for _ in range(64)])
        logits = model(src, tgt)
        loss = F.cross_entropy(logits.reshape(-1, TV), tgt[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
    pred, _ = model.greedy(test_src)
    preds = [decode(p) for p in pred]
    by_len = {}
    for (s, t), p in zip(test, preds):
        k = "1-4桁" if len(t) <= 4 else ("5-8桁" if len(t) <= 8 else "9-12桁")
        by_len.setdefault(k, []).append(p == t)
    name = "Attention あり" if use_attn else "Attention なし"
    acc = sum(p == t for (_, t), p in zip(test, preds)) / len(test)
    detail = "  ".join(f"{k}: {sum(v)/len(v):.1%}(n={len(v)})" for k, v in sorted(by_len.items()))
    print(f"{name}: 完全一致 {acc:.1%}   {detail}   ({time.perf_counter()-t0:.0f}秒)")
    results[use_attn] = model

# ---------- Attention の重みを見る ----------
model = results[True]
for kanji in ["四百十五", "七百九", "三千二百万五十一", "八億六百万七千三"]:
    src, _ = encode([(kanji, "0")])
    pred, attns = model.greedy(src)
    out = decode(pred[0])
    print(f"\n{kanji} → {out}")
    print("      " + " ".join(f"{c:>2}" for c in kanji + "$"))
    for t, ch in enumerate(out):
        row = attns[t][0][:len(kanji) + 1]
        print(f"  {ch} : " + " ".join(f"{int(v*99):2d}" if v > 0.05 else " ." for v in row))
```

### 実行結果①:正解率

```
Attention なし: 完全一致 88.6%   1-4桁: 100.0%(n=335)  5-8桁: 97.6%(n=330)  9-12桁: 68.4%(n=335)   (63秒)
Attention あり: 完全一致 97.8%   1-4桁: 99.7%(n=335)  5-8桁: 98.2%(n=330)  9-12桁: 95.5%(n=335)   (123秒)
```

| 桁数 | Attention なし | Attention あり |
|---|---|---|
| 1〜4桁 | 100.0% | 99.7% |
| 5〜8桁 | 97.6% | 98.2% |
| **9〜12桁** | **68.4%** | **95.5%** |

**短い入力ではほぼ差がなく、長い入力で大きな差が出ました。** これは 4.2 の「ボトルネックは入力が長いほど深刻になる」をそのまま再現しています。短い数なら1本のベクトルに十分詰め込めますが、億の位まである長い数では詰め込みきれません。

### 実行結果②:Attention の重み(数字は重み×99、5%未満は「.」)

```
四百十五 → 415
       四  百  十  五  $
  4 : 98  .  .  .  .
  1 :  .  . 99  .  .
  5 :  .  .  . 99  .

七百九 → 709
       七  百  九  $
  7 : 98  .  .  .
  0 :  .  . 98  .
  9 :  .  . 98  .

三千二百万五十一 → 3200051
       三  千  二  百  万  五  十  一  $
  3 : 98  .  .  .  .  .  .  .  .
  2 :  .  . 99  .  .  .  .  .  .
  0 :  .  .  .  . 98  .  .  .  .
  0 :  .  .  .  . 98  .  .  .  .
  0 :  .  .  .  .  . 99  .  .  .
  5 :  .  .  .  .  . 99  .  .  .
  1 :  .  .  .  .  .  .  . 99  .

八億六百万七千三 → 80600703
       八  億  六  百  万  七  千  三  $
  8 : 99  .  .  .  .  .  .  .  .
  0 :  .  . 20  .  .  .  . 33 44
  6 :  .  . 90  .  .  .  .  8  .
  0 :  .  .  .  . 99  .  .  .  .
  0 :  .  .  .  .  . 98  .  .  .
  7 :  .  .  .  .  . 98  .  .  .
  0 :  .  .  .  .  .  .  . 98  .
  3 :  .  .  .  .  .  .  . 99  .
```

**読み取れること**

1. **成功例(415、709)**:「4」を出すときは「四」、「1」を出すときは「十」、「5」を出すときは「五」を見ています。誰も教えていないのに、**入力と出力の対応関係(アライメント)を自分で学習**しています。「709」の「0」を出すときに「九」を見ているのも合理的です。「十の位がない」ことは、「百」の次にすぐ「九」が来ることから分かるからです。

2. **失敗例(三千二百万五十一、八億六百万七千三)**:
   - 正解は「32000051」と「806007003」ですが、どちらも**0が1つ足りません**。
   - 「0」を何個出すかは、ある1か所を見れば分かるものではありません。位取りから**数える**必要があります。Attention は「どこを見るか」は得意ですが、「何個出したか」を数えるのは苦手です。
   - 長い数の正解率は全体で95.5%ですが、この例のように**0がたくさん続く数**で間違いが集中しています。

> **教訓**:Attention の重みは「モデルが何を見たか」を教えてくれますが、「なぜその出力になったか」を完全に説明するわけではありません。この点は第20回の解釈性で扱います。

### 実装中に起きたバグ:PAD を読ませてしまう問題

最初のバージョンでは、エンコーダの GRU に**パディング(PAD)ごと入力を読ませて**いました。すると、テストでは1000件まとめて推論すると正解率が高いのに、「四百十五」を1件だけ推論すると「5」と出力されるという現象が起きました。

**原因**:バッチ内の長さをそろえるための PAD まで GRU が読み込むので、最終状態 $h_S$ が「後ろに PAD がいくつ続いたか」に左右されます。学習時はいつも PAD がたくさん付いていたので、PAD がない入力は**学習時と分布が違う入力**になっていました。

**修正**:`pack_padded_sequence` を使い、各系列の本当の長さまでしか読ませないようにしました(上のコードの `encode` メソッド)。

> **実務での教訓**:「バッチでまとめて推論したときと、1件ずつ推論したときで結果が変わる」のは、パディングやマスクの扱いのバグの典型的なサインです。Transformer でも、Attention のマスク(第5回)を間違えると同じことが起きます。

---

## 4.7 2015年から変わったこと・変わっていないこと

| 変わっていない | 変わった |
|---|---|
| 条件付き言語モデル $P(y\mid x)$ という定式化 | エンコーダ・デコーダ:RNN → **Transformer** |
| Attention の「重み付き平均」という仕組み | Attention の使い方:デコーダ→エンコーダの補助 → **モデルの中心(Self-Attention)** |
| Teacher forcing による学習 | 構成:エンコーダ・デコーダ → **デコーダのみ**(GPT 系)が主流 |
| Beam search(翻訳では今も使われる) | 生成:Beam search → **サンプリング**(チャット型 LLM) |
| | 評価:BLEU/ROUGE → **LLM による評価**、人手評価 |

---

## 4.8 まとめ

- Seq2seq は「入力を条件とした言語モデル」。エンコーダで読み、デコーダで生成する。
- Attention 以前は、入力全体を**1本のベクトル**に詰め込むボトルネックがあり、長い入力で性能が落ちた。
- Attention は、出力の各ステップで入力の全位置を**重み付きで参照**する。実験では、9〜12桁の正解率が 68.4% から 95.5% に上がった。
- Attention は **Query・Key・Value** による「柔らかい検索」として一般化できる。同じ系列から Q・K・V を作れば **Self-Attention**(第5回)になる。
- Attention の重みは解釈の手がかりになるが、すべてを説明するわけではない。
- パディングとマスクの扱いは、バグの温床になる。

---

## 確認問題

**基礎**
1. Attention なしの Seq2seq で、入力が長いほど性能が落ちるのはなぜですか？ 4.6 の実験結果を使って説明してください。
2. 4.4 の Query・Key・Value の言葉を使って、Cross-Attention と Self-Attention の違いを説明してください。

**導出**
3. Attention の重み $\alpha_{t,i}$ がすべて等しい($\alpha_{t,i} = 1/S$)とき、文脈ベクトル $c_t$ は何になりますか？ これは第1回のどの手法と同じですか？
4. 内積スコア $s_t^\top h_i$ を使う場合、$s_t$ と $h_i$ の次元 $d$ が大きくなるとスコアの値はどうなりますか？ $s_t$ と $h_i$ の各成分が平均0・分散1で独立だと仮定して、スコアの分散を求めてください。(第5回の $\sqrt{d}$ で割る理由につながります)

**応用(法律)**
5. 判決文(数万文字)から判決要旨を生成する Seq2seq モデルを作るとします。ROUGE のスコアは高いのに、法律家から「使えない」と言われました。どんな問題が考えられますか？

**コード**
6. 4.6 のコードで、出力に「0」が続くと間違えやすいという問題がありました。データの作り方を工夫して、この問題を改善してください。例えば、`sample()` で0を多く含む数(10万、3000万50など)の割合を増やすと、正解率はどう変わるでしょうか。
