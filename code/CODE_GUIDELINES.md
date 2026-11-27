# 講義サンプルコードの作成要件

この講義(全20回)でサンプルコードを作るときに守るルール。**第5回以降のコードすべてに適用する。**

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

---

## 3. テンプレート

```python
"""第N回:〇〇 のサンプルコード
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lessonN_xxx.py
"""
import torch, torch.nn as nn, torch.nn.functional as F

# ==================== 設定 ====================
SEED          = 0       # 乱数のシード
TRAIN_STEPS   = 1000    # 学習の総ステップ数
LOG_INTERVAL  = 100     # 何ステップごとに損失を表示するか
BATCH_SIZE    = 32      # ミニバッチのサイズ
LEARNING_RATE = 3e-3    # 学習率
NUM_EXAMPLES_TO_SHOW = 3  # 可視化で表示する例の数

# ==================== データ・モデル ====================
def build_data():
    """学習用・検証用のデータを作って返す"""
    ...
    return train_data, val_data

class Model(nn.Module):
    ...

# ==================== 各フェーズ ====================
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
| 講義本文 | `dir_lesson_nlp_dl/` | `lesson5_self_attention.md` |
| 確認問題の回答と解説 | `dir_lesson_nlp_dl/` | `lesson5_answers.md` |

講義を追加したら、`curriculum.md` の目次にリンクを追記する。

---

## 5. 適用範囲

- **第5回以降**のコードに適用する。
- 第1〜4回のコードは作成時の形のまま(必要になったら、この要件に合わせて書き直す)。
