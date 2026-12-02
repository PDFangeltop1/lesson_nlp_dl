"""確認問題 応用6:学習時より長い入力を入れると、位置符号化に何が起きるかを確かめる。

学習はしないので check_phase() と visualize() だけを呼ぶ。
"""
import math

import torch
import torch.nn as nn

TRAIN_MAX_LEN = 4096   # 学習時の最大長
INPUT_LEN = 20000      # 入れたい判決文の長さ
D_HEAD = 128           # 1ヘッドの次元(Llama 系と同じ)
ROPE_BASE = 10000.0    # RoPE の周波数の底
SHOW_PAIRS = [0, 16, 32, 48, 56, 60, 63]  # 表示する次元ペアの番号


def rope_freqs(d: int, base: float) -> torch.Tensor:
    """次元ペアごとの回転の速さ θ_i = base^(-2i/d) を返す。"""
    return base ** (-torch.arange(0, d, 2).float() / d)


def check_phase() -> None:
    """(a) 学習型埋め込みのエラーと、(b) RoPE の角度の範囲を確認する。"""
    print("(a) 学習型の位置埋め込み")
    pos_emb = nn.Embedding(TRAIN_MAX_LEN, 8)
    try:
        pos_emb(torch.arange(INPUT_LEN))
    except IndexError as e:
        print(f"  エラー: {type(e).__name__}: {e}")

    print("\n(b) RoPE:計算自体はできるが、角度が学習時の範囲を超える次元がある")
    theta = rope_freqs(D_HEAD, ROPE_BASE)
    print(f"  {'ペア':>4} {'1周の長さ(トークン)':>18} {'学習時の最大角度(周)':>20} {'20000での角度(周)':>18}  学習中に1周した?")
    for i in SHOW_PAIRS:
        period = 2 * math.pi / theta[i].item()
        a_train = TRAIN_MAX_LEN / period
        a_in = INPUT_LEN / period
        print(f"  {i:>4} {period:>18.1f} {a_train:>20.3f} {a_in:>18.3f}  {'はい' if a_train >= 1 else 'いいえ(未知の角度が出る)'}")

    scale = TRAIN_MAX_LEN / INPUT_LEN
    print(f"\n(c) 位置補間:位置を {scale:.4f} 倍して使う")
    i = SHOW_PAIRS[-1]
    period = 2 * math.pi / theta[i].item()
    print(f"  ペア{i}: 20000での角度 {INPUT_LEN / period:.3f}周 → 補間後 {INPUT_LEN * scale / period:.3f}周"
          f"(学習時の最大 {TRAIN_MAX_LEN / period:.3f}周 以内)")


def visualize() -> None:
    """結果の読み方を表示する。"""
    print("\n読み方: 回転の遅い次元は、学習中に一部の角度しか見ていない。"
          "\n        20000 トークンでは見たことのない角度(=見たことのない距離)が出て、精度が落ちる。")


def main() -> None:
    """確認と表示を実行する。"""
    check_phase()
    visualize()


if __name__ == "__main__":
    main()
