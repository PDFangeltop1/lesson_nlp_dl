"""第10回 基礎2:指示データを何エポック学習したかを計算する。"""
from __future__ import annotations

# ==================== 設定 ====================
NUM_EXAMPLES = 990      # 指示データの数(A 420 + B 420 + C 150)
BATCH_SIZE = 32         # 1ステップのバッチの例数
NUM_STEPS = 800         # 学習ステップ数
MIX_RATE = 0.5          # 混合の設定で、バッチのうち事前学習データにする割合
WRONG_EXAMPLES = 900    # 解答で使われていた数(比較用)


def epochs(n_examples: int, batch: float, steps: int) -> float:
    """見た例の総数 ÷ データ数 = エポック数。"""
    return batch * steps / n_examples


def check_phase() -> None:
    """(a)(b) を計算する。"""
    a = epochs(NUM_EXAMPLES, BATCH_SIZE, NUM_STEPS)
    b = epochs(NUM_EXAMPLES, BATCH_SIZE * (1 - MIX_RATE), NUM_STEPS)
    w = epochs(WRONG_EXAMPLES, BATCH_SIZE, NUM_STEPS)
    print(f"(a) {BATCH_SIZE}×{NUM_STEPS}/{NUM_EXAMPLES} = {a:.2f} エポック")
    print(f"(b) {BATCH_SIZE * (1 - MIX_RATE):.0f}×{NUM_STEPS}/{NUM_EXAMPLES} = {b:.2f} エポック")
    print(f"参考:データ数を {WRONG_EXAMPLES} とすると {w:.2f} エポック")


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """計算を実行する。"""
    check_phase()
    visualize()


if __name__ == "__main__":
    main()
