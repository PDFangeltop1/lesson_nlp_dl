"""確認問題 基礎1:設定を変えたミニGPTのパラメータ数を、式と実際のモデルで比べる。

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson7_q1_param_count.py --config dir_lesson_nlp_dl/configs/lesson7_answers/q1/d256_l6_t256.yaml

学習はしないので check_phase() と visualize() だけを呼ぶ。結果は data/lesson7_answers_results/q1/<YAML の名前>/ に保存する。
"""
import logging
import sys
from pathlib import Path

import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.minigpt import MiniGPT  # noqa: E402
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第7回のファイルと同じログの形


def formula(V: int, d: int, L: int, T: int) -> dict:
    """部品ごとのパラメータ数を式で計算する。"""
    return {"文字埋め込み Vd": V * d, "位置埋め込み Td": T * d,
            "ブロック L(12d²+13d)": L * (12 * d * d + 13 * d), "最後の LayerNorm 2d": 2 * d}


def count(model: nn.Module) -> int:
    """モデルのパラメータ数を数える(共有された重みは1回だけ)。"""
    return sum(p.numel() for p in model.parameters())


def check_phase(cfg) -> tuple[dict, int, int]:
    """YAML の設定でモデルを作り、重み共有あり・なしのパラメータ数を数える。"""
    V, m = cfg.vocab_size, cfg.model
    tied = MiniGPT(V, cfg)
    untied = MiniGPT(V, cfg)
    untied.head.weight = nn.Parameter(untied.head.weight.detach().clone())  # 共有をやめる
    return formula(V, m.d_model, m.num_layers, m.block_size), count(tied), count(untied)


def visualize(parts: dict, tied: int, untied: int) -> None:
    """式の内訳と実際の数を表示する。"""
    for k, v in parts.items():
        print(f"  {k:<22} {v:>12,}")
    print(f"  {'式の合計':<22} {sum(parts.values()):>12,}")
    print(f"  {'実際(重み共有あり)':<22} {tied:>12,}")
    print(f"  {'実際(重み共有なし)':<22} {untied:>12,}  増加 {untied - tied:,}")


def main() -> None:
    """確認と表示を実行し、結果を保存する。"""
    cfg, run_dir = setup()
    parts, tied, untied = check_phase(cfg)
    visualize(parts, tied, untied)
    save_result(run_dir, {"parts": parts, "formula_total": sum(parts.values()), "tied": tied, "untied": untied})


if __name__ == "__main__":
    main()
