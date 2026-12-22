# 講義サンプルコードの作成要件

この講義(全30回)でサンプルコードを作るときに守るルール。**第5回以降のコードすべてに適用する。**

---

## 1. 目的

- 学習フェーズと評価フェーズの**挙動を、それぞれ分けて観察できる**こと。
- パラメータを変えて試すときに、**どこを書き換えればよいかが一目で分かる**こと。
- 講義を読みながら、自分で動かして確かめられること。

---

## 2. 必須要件

### 2.1 すべての講義にサンプルコードを入れる

- 各回に、実際に動かせるコードを最低1つ入れる。
- できるだけ**法律ドメインの例**(条文、判例、契約書など)を使う。

### 2.2 プログラムの構成:main と各フェーズの関数に分ける

- `if __name__ == "__main__":` から `main()` を呼び出す。
- `main()` の中で、次の関数を順番に呼び出す。

| 関数 | 役割 | 返すもの |
|---|---|---|
| `sanity_checks()` | 学習前の確認(2.5節)。期待する値と並べて表示する | なし |
| `train_phase()` | 学習。損失の推移などをログに出す | 学習済みモデル、学習履歴(損失など) |
| `val_phase()` | 評価。検証データで指標(損失、PPL、正解率など)を計算する | 評価指標 |
| `visualize()` | 可視化。損失曲線、Attention の重み、生成例などを表示する | なし |

- 各フェーズは**独立した関数**にし、`main()` の中でコメントアウトしたり、対話モードから個別に呼び出したりして、1つずつ確かめられるようにする。
- 学習に時間がかかる回では、学習済みモデルを保存・読み込みする関数(`save_model()` / `load_model()`)も用意し、学習をやり直さずに評価だけを実行できるようにする。
- 必要に応じて、データ準備(`build_data()`)やモデル定義(クラス)も関数・クラスとして分ける。

### 2.3 数値を直接書かない:設定値はファイル冒頭にまとめて名前を付ける

- `for _ in range(5000):` のように**数値を直接書かない**。
- ファイル冒頭の設定欄で名前を付けて定義し、本体ではその変数を使う。

```python
# 悪い例
for _ in range(5000):
    ...
    if step % 500 == 0:
        ...

# 良い例
TRAIN_STEPS  = 5000   # 学習の総ステップ数
LOG_INTERVAL = 500    # 何ステップごとにログを出すか

for step in range(TRAIN_STEPS):
    ...
    if step % LOG_INTERVAL == 0:
        ...
```

- 対象は、ループの回数、ログを出す間隔、バッチサイズ、系列長、学習率、モデルの次元、乱数のシード、表示する例の数など。
- 各設定値には、**何を意味するかのコメント**を付ける。
- 例外:`range(len(data))` のようにデータから決まる値や、`x[:, -1]`(最後の要素)のように意味が明らかな添字は、そのまま書いてよい。

### 2.4 実行して確認してから載せる

- コードは `review_nlp_dl/.venv` の環境で**実際に実行**し、その出力を講義ファイルに載せる。
- 予想と実際の結果が違ったときは、講義の中でその違いと理由を正直に書く。
- 実行環境(torch のバージョン、CPU/GPU、実行時間の目安)を併記する。


### 2.5 本番のデータで学習する前に、小さいデータで sanity check を行う

数分〜数十分かかる学習を始める前に、**数秒〜1分で終わる確認**を挟む。バグがあると、学習が終わってから気づいてやり直すことになり、時間を無駄にする。

- `sanity_checks()` という関数にまとめ、`main()` の中で `train_phase()` の**前に**呼ぶ。
- 結果は「期待する値」と並べて表示する。例:`初期損失 6.839(期待値 ln V = 6.807)`
- 1つでも期待から大きく外れたら、本番の学習を始めない。

#### 必ず行う確認

| # | 確認すること | やり方 | 期待する結果 | 見つかるバグの例 |
|---|---|---|---|---|
| 1 | **因果マスクの漏れ** | 位置 t より後ろの入力を変え、位置 0〜t の出力が変わらないか比べる | 差が 0(または 1e-6 程度) | マスクの書き忘れ、`tril` と `triu` の取り違え |
| 2 | **初期化と初期損失** | 学習前に1バッチで損失を計算する | 分類なら ≈ ln(クラス数)。言語モデルなら ≈ ln V | 初期化が大きすぎる(第7回 基礎2、第8回で実際に発生:初期損失 87) |
| 3 | **1バッチ過学習** | 同じ1バッチだけで数百ステップ学習する | 損失がほぼ 0 まで下がる | `zero_grad` 忘れ、`opt.step()` 忘れ、正解のずれ、学習率 0 |
| 4 | **学習率・ウォームアップ・クリッピング** | 本番と同じ設定で数十〜数百ステップだけ学習し、損失と勾配ノルムを表示する | 損失が NaN にならない。急に跳ね上がらない。勾配ノルムが極端に大きくない | 学習率が大きすぎる、ウォームアップがない、クリッピングがない |
| 5 | **勾配がすべてのパラメータに届いているか** | `loss.backward()` のあと、各パラメータの `.grad` が `None` でなく、0 だけでもないか調べる | 学習するはずのパラメータすべてに勾配がある | 使っていない層、`detach()` の入れすぎ、重み共有の失敗 |
| 6 | **データと正解の対応** | 1バッチの入力と正解を文字に戻して表示する | 正解が入力を1つずらしたものになっている、など | 1文字ずらし忘れ(第7回 基礎3)、ラベルの取り違え |

#### 必要に応じて行う確認

| # | 確認すること | いつ行うか | やり方 |
|---|---|---|---|
| 7 | **数値微分による勾配チェック** | 逆伝播を自分で書いたとき(第2・5回のように) | `torch.autograd.gradcheck`(float64)か、中心差分 $(f(x+\epsilon)-f(x-\epsilon))/2\epsilon$ と比べる。相対誤差 1e-6 以下が目安 |
| 8 | **テンソルの形** | 新しいモデルを書いたとき | 各層の出力の形を表示し、講義の式と一致するか確かめる |
| 9 | **パラメータ数** | 新しいモデルを書いたとき | 手で計算した数と `sum(p.numel() …)` が一致するか |
| 10 | **学習データと検証データの重なり** | データを分けたとき | 同じ文(条文)が両方に入っていないか確かめる |
| 11 | **`train()` と `eval()` の切り替え** | ドロップアウトや正規化を使うとき | `eval()` で同じ入力を2回入れて、出力が同じになるか |
| 12 | **保存と読み込み** | `save_model()` / `load_model()` を作ったとき | 保存して読み込んだモデルの出力が、元のモデルと一致するか |
| 13 | **実行時間の見積もり** | 学習が数分以上かかるとき | 20 ステップの時間を測り、全ステップの時間を見積もって表示する |
| 14 | **乱数の再現性** | 結果を講義に載せるとき | 同じシードで2回実行し、最初の数ステップの損失が一致するか |

---

## 3. テンプレート

```python
"""第N回:〇〇 のサンプルコード
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lessonN_xxx.py
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F

# ==================== 設定 ====================
SEED          = 0       # 乱数のシード
TRAIN_STEPS   = 1000    # 学習の総ステップ数
LOG_INTERVAL  = 100     # 何ステップごとに損失を表示するか
BATCH_SIZE    = 32      # ミニバッチのサイズ
LEARNING_RATE = 3e-3    # 学習率
VOCAB_SIZE    = 100     # 語彙数(初期損失の期待値 ln V に使う)
NUM_EXAMPLES_TO_SHOW = 3  # 可視化で表示する例の数

# ==================== データ・モデル ====================
def build_data():
    """学習用・検証用のデータを作って返す"""
    ...
    return train_data, val_data

class Model(nn.Module):
    ...

# ==================== 各フェーズ ====================
def sanity_checks(model, train_data):
    """学習前の確認(2.5節):期待する値と並べて表示する"""
    x, y = get_batch(train_data)
    # (2) 初期損失 ≈ ln V
    model.eval()
    with torch.no_grad():
        _, loss = model(x, y)
    print(f"初期損失 {loss.item():.3f}(期待値 ln V = {math.log(VOCAB_SIZE):.3f})")
    # (1) 因果マスクの漏れ:位置 t より後ろを変えても、0〜t の出力は同じはず
    t = x.size(1) // 2
    x2 = x.clone()
    x2[:, t + 1:] = torch.randint(VOCAB_SIZE, x2[:, t + 1:].shape)
    with torch.no_grad():
        diff = (model(x)[0][:, :t + 1] - model(x2)[0][:, :t + 1]).abs().max().item()
    print(f"未来を変えたときの出力の差 {diff:.2e}(期待値 0)")
    # (5) すべてのパラメータに勾配が届くか
    model.train()
    model.zero_grad()
    model(x, y)[1].backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    print(f"勾配が届いていないパラメータ {no_grad}(期待値 [])")
    model.zero_grad()
    # (3) 1バッチ過学習、(4) 短い学習で NaN・跳ね上がりがないか、(6) データの表示 なども必要に応じて

def train_phase(model, train_data):
    """学習:損失の推移を表示し、学習済みモデルと履歴を返す"""
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history = []
    model.train()
    for step in range(TRAIN_STEPS):
        ...
        history.append(loss.item())
        if step % LOG_INTERVAL == 0:
            print(f"step {step:5d}  loss {loss.item():.4f}")
    return model, history

def val_phase(model, val_data):
    """評価:検証データでの指標を計算して返す"""
    model.eval()
    with torch.no_grad():
        ...
    print(f"val_loss {val_loss:.4f}")
    return {"val_loss": val_loss}

def visualize(model, history, val_data):
    """可視化:損失曲線や予測例などを表示する"""
    ...

# ==================== 実行 ====================
def main():
    torch.manual_seed(SEED)
    train_data, val_data = build_data()
    model = Model()

    sanity_checks(model, train_data)      # 本番の学習の前に確認する
    model, history = train_phase(model, train_data)
    metrics = val_phase(model, val_data)
    visualize(model, history, val_data)

if __name__ == "__main__":
    main()
```

---

## 4. ファイルの置き場所と名前

| 種類 | 置き場所 | 名前の例 |
|---|---|---|
| 講義のサンプルコード | `dir_lesson_nlp_dl/code/lecture/` | `lesson5_self_attention.py` |
| 確認問題の解答コード | `dir_lesson_nlp_dl/code/answers/` | `lesson5_q3_scaling.py` |
| 講義本文 | `dir_lesson_nlp_dl/lessons/lessonNN/` | `lessons/lesson05/lesson5_self_attention.md` |
| 確認問題の回答と解説 | `dir_lesson_nlp_dl/lessons/lessonNN/` | `lessons/lesson05/lesson5_answers.md` |

講義を追加したら、`README.md` の目次にリンクを追記する。

---

## 5. 適用範囲

- **第5回以降**のコードに適用する。
- 第1〜4回のコードは作成時の形のまま(必要になったら、この要件に合わせて書き直す)。
