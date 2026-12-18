"""確認問題 基礎2:初期化の標準偏差を変えたときの、初期損失・ロジットの大きさ・最大確率を比べる。

実行方法:review_nlp_dl フォルダで、1 回に 1 つの設定を回し、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson7_q2_init_loss.py --config dir_lesson_nlp_dl/configs/lesson7_answers/q2/std0.02.yaml
    (std0.1.yaml、std0.3.yaml、std1.0.yaml も同じように回す)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson7_q2_init_loss.py     # まとめ:保存した結果から表を出す

学習はしないので check_phase() と visualize() だけを呼ぶ。結果は data/lesson7_answers_results/q2/<YAML の名前>/ に保存する。
"""
import logging
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.data import build_data, get_batch  # noqa: E402
from common.cfg.minigpt import MiniGPT  # noqa: E402
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR  # noqa: E402
from common.results import load_results, save_result  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第7回のファイルと同じログの形
CONFIG_DIR = CONFIGS_DIR / "lesson7_answers/q2"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ


@torch.no_grad()
def check_phase(cfg) -> dict:
    """YAML の init_std でモデルを作り、学習前に1バッチで損失などを測る。"""
    train, _, vocab = build_data(cfg)
    torch.manual_seed(cfg.seed)
    model = MiniGPT(len(vocab), cfg).eval()
    torch.manual_seed(cfg.seed)
    x, y = get_batch(train, cfg)
    logits, loss = model(x, y)
    p = logits.softmax(-1)
    p_correct = p.gather(-1, y.unsqueeze(-1)).mean().item()
    return {"init_std": cfg.model.init_std, "loss": loss.item(), "logit_std": logits.std().item(),
            "p_max": p.max(-1).values.mean().item(), "p_correct": p_correct, "vocab_size": len(vocab)}


def visualize(rows: list[dict]) -> None:
    """結果の表を表示する(init_std の小さい順)。"""
    V = rows[0]["vocab_size"]
    print(f"ln V = {math.log(V):.3f}、一様分布の確率 1/V = {1 / V:.5f}")
    print(f"{'INIT_STD':>9} {'初期損失':>9} {'ロジットの標準偏差':>16} {'最大確率の平均':>12} {'正解の確率の平均':>14}")
    for r in sorted(rows, key=lambda r: r["init_std"]):
        print(f"{r['init_std']:>9} {r['loss']:>9.3f} {r['logit_std']:>16.3f} {r['p_max']:>12.4f} {r['p_correct']:>14.5f}")


def main() -> None:
    """--config があれば 1 つの設定を測って保存し、なければ保存した結果をまとめて表にする。"""
    if "--config" not in sys.argv:
        results = load_results(results_dir_of(CONFIG_DIR))
        if results:
            visualize(list(results.values()))
        return
    cfg, run_dir = setup()
    row = check_phase(cfg)
    visualize([row])
    save_result(run_dir, row)


if __name__ == "__main__":
    main()
