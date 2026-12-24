"""補講10c の材料:課題B の正解率は、条番号の小ささ・トークン数で説明できるか(モデルを使わない。数秒)。

lesson10c_b_full.py(SFT 後の課題B の正誤)と lesson10c_b_full_base.py(条番号のトークン数)の結果を読み、
SFT学習 の 420 条について、番号の範囲ごと・トークン数ごとの正解率を出す。
総則が覚えやすいのが「番号が小さいから」だけなら、桁やトークン数をそろえると総則と他の編の差は消えるはず。

実行方法:review_nlp_dl フォルダで(先に上の 2 つのスクリプトを回しておく)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10c_number_size.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))             # code/ を足す(common を読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lesson10c_b_full の関数を使うため
from common.paths import CONFIGS_DIR  # noqa: E402
from common.config import results_dir_of  # noqa: E402
from common.results import load_results  # noqa: E402
from lesson10c_b_full import head_number, part_of  # noqa: E402

RANGES = [(1, 99, "1〜99"), (100, 174, "100〜174(総則)"), (175, 398, "175〜398"),
          (399, 724, "399〜724"), (725, 1050, "725〜")]                  # 番号の範囲(38〜84 は削除された条で、データにない)
SAME_DIGITS = [(100, 174, "総則 100〜174"), (175, 249, "物権 175〜249")]  # どちらも 3 桁の番号
MIN_N = 5                                                               # 比べる組の、最低の条数
log = logging.getLogger(__name__)


def rate(rows: list) -> float:
    """[(条番号, 出力, 正誤)] の正解率。"""
    return sum(c for _, _, c in rows) / len(rows)


def by_range(sft: dict, keys: list, ranges: list) -> None:
    """番号の範囲ごとの正解率を、モデルごとに表にする。"""
    print(f"{'範囲':16s}{'条':>4s}" + "".join(f"{f'({i + 1})':>6s}" for i in range(len(keys))) + "  平均")
    for lo, hi, label in ranges:
        rs = [rate([r for r in sft[k]["groups"]["SFT学習"] if lo <= head_number(r[0]) <= hi]) for k in keys]
        n = sum(lo <= head_number(r[0]) <= hi for r in sft[keys[0]]["groups"]["SFT学習"])
        print(f"{label:16s}{n:4d}" + "".join(f"{x:6.0%}" for x in rs) + f"{sum(rs) / len(rs):6.0%}")


def main() -> None:
    """番号の小ささ・トークン数と、課題B の正解率の関係を表示する。"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    log.info("開始")
    sft = load_results(results_dir_of(CONFIGS_DIR / "lesson10c" / "b_full"))
    base = load_results(results_dir_of(CONFIGS_DIR / "lesson10c" / "b_full_base"))
    keys = sorted(k for k in sft if k in base)
    print("(列の番号) " + "、".join(f"({i + 1}) {sft[k]['name']}" for i, k in enumerate(keys)))

    print("\n=== 番号の範囲ごとの正解率(SFT学習)===")
    by_range(sft, keys, RANGES)
    print("\n=== 桁をそろえて、総則と物権を比べる ===")
    by_range(sft, keys, SAME_DIGITS)

    print("\n=== 条番号のトークン数ごとの正解率(各モデル自身のトークナイザ)。トークン数[条数]正解率 ===")
    for i, k in enumerate(keys):
        ntok = {r["head"]: r["トークン数"] for r in base[k]["groups"]["SFT学習"]}
        cells = []
        for t in sorted(set(ntok.values())):
            rows = [r for r in sft[k]["groups"]["SFT学習"] if ntok[r[0]] == t]
            cells.append(f"{t}tok[{len(rows)}]{rate(rows):4.0%}")
        print(f"({i + 1}) {sft[k]['name']:18s}" + "  ".join(cells))

    print(f"\n=== 同じトークン数の中で、総則とそれ以外を比べる(どちらも {MIN_N} 条以上ある組だけ)===")
    for i, k in enumerate(keys):
        ntok = {r["head"]: r["トークン数"] for r in base[k]["groups"]["SFT学習"]}
        cells = []
        for t in sorted(set(ntok.values())):
            rows = [r for r in sft[k]["groups"]["SFT学習"] if ntok[r[0]] == t]
            gen = [r for r in rows if part_of(r[0]).endswith("総則")]
            other = [r for r in rows if not part_of(r[0]).endswith("総則")]
            if len(gen) >= MIN_N and len(other) >= MIN_N:
                cells.append(f"{t}tok 総則{rate(gen):4.0%}[{len(gen)}] 他{rate(other):4.0%}[{len(other)}]")
        print(f"({i + 1}) {sft[k]['name']:18s}" + "  ".join(cells))
    log.info("終了")


if __name__ == "__main__":
    main()
