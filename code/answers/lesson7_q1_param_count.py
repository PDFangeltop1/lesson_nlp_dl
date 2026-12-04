"""確認問題 基礎1:設定を変えたミニGPTのパラメータ数を、式と実際のモデルで比べる。

学習はしないので check_phase() と visualize() だけを呼ぶ。
"""
import sys
from pathlib import Path

import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402

VOCAB_SIZE = 904   # 講義のデータの語彙数(<unk> を含む)
NEW_D = 256        # 変更後の D_MODEL
NEW_LAYERS = 6     # 変更後の NUM_LAYERS
NEW_BLOCK = 256    # 変更後の BLOCK_SIZE
NEW_HEADS = 8      # 256 を割り切るヘッド数


def formula(V: int, d: int, L: int, T: int) -> dict:
    """部品ごとのパラメータ数を式で計算する。"""
    return {"文字埋め込み Vd": V * d, "位置埋め込み Td": T * d,
            "ブロック L(12d²+13d)": L * (12 * d * d + 13 * d), "最後の LayerNorm 2d": 2 * d}


def count(model: nn.Module) -> int:
    """モデルのパラメータ数を数える(共有された重みは1回だけ)。"""
    return sum(p.numel() for p in model.parameters())


def check_phase() -> tuple[dict, int, int]:
    """設定を書き換えてモデルを作り、重み共有あり・なしのパラメータ数を数える。"""
    g.D_MODEL, g.NUM_LAYERS, g.BLOCK_SIZE, g.NUM_HEADS = NEW_D, NEW_LAYERS, NEW_BLOCK, NEW_HEADS
    tied = g.MiniGPT(VOCAB_SIZE)
    untied = g.MiniGPT(VOCAB_SIZE)
    untied.head.weight = nn.Parameter(untied.head.weight.detach().clone())  # 共有をやめる
    return formula(VOCAB_SIZE, NEW_D, NEW_LAYERS, NEW_BLOCK), count(tied), count(untied)


def visualize(parts: dict, tied: int, untied: int) -> None:
    """式の内訳と実際の数を表示する。"""
    for k, v in parts.items():
        print(f"  {k:<22} {v:>12,}")
    print(f"  {'式の合計':<22} {sum(parts.values()):>12,}")
    print(f"  {'実際(重み共有あり)':<22} {tied:>12,}")
    print(f"  {'実際(重み共有なし)':<22} {untied:>12,}  増加 {untied - tied:,}")


def main() -> None:
    """確認と表示を実行する。"""
    visualize(*check_phase())


if __name__ == "__main__":
    main()
