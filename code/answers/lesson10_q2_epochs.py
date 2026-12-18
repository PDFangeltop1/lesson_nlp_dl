"""第10回 基礎2:指示データを何エポック学習したかを計算する。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10_q2_epochs.py --config dir_lesson_nlp_dl/configs/lesson10_answers/q2/epochs.yaml
結果は data/lesson10_answers_results/q2/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402



def epochs(n_examples: int, batch: float, steps: int) -> float:
    """見た例の総数 ÷ データ数 = エポック数。"""
    return batch * steps / n_examples


def check_phase(cfg) -> dict:
    """(a)(b) を計算する。"""
    NUM_EXAMPLES, BATCH_SIZE, NUM_STEPS = cfg.num_examples, cfg.batch_size, cfg.num_steps
    MIX_RATE, WRONG_EXAMPLES = cfg.mix_rate, cfg.wrong_examples
    a = epochs(NUM_EXAMPLES, BATCH_SIZE, NUM_STEPS)
    b = epochs(NUM_EXAMPLES, BATCH_SIZE * (1 - MIX_RATE), NUM_STEPS)
    w = epochs(WRONG_EXAMPLES, BATCH_SIZE, NUM_STEPS)
    print(f"(a) {BATCH_SIZE}×{NUM_STEPS}/{NUM_EXAMPLES} = {a:.2f} エポック")
    print(f"(b) {BATCH_SIZE * (1 - MIX_RATE):.0f}×{NUM_STEPS}/{NUM_EXAMPLES} = {b:.2f} エポック")
    print(f"参考:データ数を {WRONG_EXAMPLES} とすると {w:.2f} エポック")
    return {"a": a, "b": b, "wrong": w}


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """計算を実行して保存する。"""
    cfg, run_dir = setup()
    save_result(run_dir, check_phase(cfg))
    visualize()


if __name__ == "__main__":
    main()
