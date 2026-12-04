"""確認問題 基礎2:初期化の標準偏差を変えたときの、初期損失・ロジットの大きさ・最大確率を比べる。

学習はしないので check_phase() と visualize() だけを呼ぶ。
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402

SEED = 0
INIT_STDS = [0.02, 0.1, 0.3, 1.0]  # 比べる初期化の標準偏差


@torch.no_grad()
def check_phase() -> tuple[list[tuple], int]:
    """各 INIT_STD でモデルを作り、学習前に1バッチで損失などを測る。"""
    train, _, vocab = g.build_data()
    rows = []
    for std in INIT_STDS:
        torch.manual_seed(SEED)
        g.INIT_STD = std
        model = g.MiniGPT(len(vocab)).eval()
        torch.manual_seed(SEED)
        x, y = g.get_batch(train)
        logits, loss = model(x, y)
        p = logits.softmax(-1)
        p_correct = p.gather(-1, y.unsqueeze(-1)).mean().item()
        rows.append((std, loss.item(), logits.std().item(), p.max(-1).values.mean().item(), p_correct))
    return rows, len(vocab)


def visualize(rows: list[tuple], V: int) -> None:
    """結果の表を表示する。"""
    print(f"ln V = {math.log(V):.3f}、一様分布の確率 1/V = {1 / V:.5f}")
    print(f"{'INIT_STD':>9} {'初期損失':>9} {'ロジットの標準偏差':>16} {'最大確率の平均':>12} {'正解の確率の平均':>14}")
    for std, loss, ls, pmax, pc in rows:
        print(f"{std:>9} {loss:>9.3f} {ls:>16.3f} {pmax:>12.4f} {pc:>14.5f}")


def main() -> None:
    """確認と表示を実行する。"""
    visualize(*check_phase())


if __name__ == "__main__":
    main()
