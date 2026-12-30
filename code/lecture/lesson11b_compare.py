"""第11回の補講(11b):保存した結果から、短い条文・長い条文・合計の正解率を並べ、2 つの設定の差を符号検定で比べる(モデルは動かさない)。

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11b_compare.py

符号検定:同じ問題を 2 つのモデルに解かせ、「片方だけが正解した問題」だけを数える。差がなければ、増えた数と減った数は半々になるはず。
"""
from __future__ import annotations

import json
import logging
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import load_config  # noqa: E402
from common.paths import path_of  # noqa: E402
from common.cfg.legal_eval import score  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

SOURCES = {"llmjp": "configs/lesson10c/4_mask.yaml", "sarashina": "configs/lesson10c/sarashina/4_mask.yaml"}   # 採点の設定を読む YAML
SETTINGS = {"出発点": "0_start", "DPO 5e-6": "5_d_posneg_dpo_beta0.1", "SFT継続": "6_d_posneg_sft", "DPO 5e-7": "7_d_posneg_dpo_lr5e-7"}
COMPARE = [("出発点", "DPO 5e-6"), ("出発点", "SFT継続"), ("出発点", "DPO 5e-7"), ("SFT継続", "DPO 5e-7")]
SHORT_ONLY = {"llmjp": [("0_start", "9_d_posneg_dpo_sft_lr5e-7"), ("6_d_posneg_sft", "9_d_posneg_dpo_sft_lr5e-7"), ("7_d_posneg_dpo_lr5e-7", "9_d_posneg_dpo_sft_lr5e-7")]}   # 短い条文だけで評価した設定の比較
NUM_BINS = 4                                   # 長い条文を、プロンプトの長さの順に分ける数


def sign_test(before: list[bool], after: list[bool]) -> str:
    """正解が増えた数・減った数と、両側の符号検定の p 値を文字列で返す。"""
    up, down = (sum(y and not x for x, y in zip(*ab)) for ab in ((before, after), (after, before)))
    n = up + down
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(up, down) + 1)) / 2**n)
    return f"増 {up}・減 {down}(p={p:.2g})"


def load(model: str, kind: str, name: str) -> dict:
    """保存した結果を読む。kind は dpo(短い条文)か long(長い条文)。"""
    return json.loads(path_of(f"data/lesson11b_results/{model}/{kind}/{name}/result.json").read_text(encoding="utf-8"))["result"]


def correct(task: str, items: list[dict], res: dict, cfg) -> list[bool]:
    """問題ごとの正誤を、評価のときと同じ採点(score)で作り直し、保存した正解率と同じことを確かめる。"""
    ok = [score(task, p["head"], p["head"], o, cfg) for p, o in zip(items, res["outputs"])]
    assert len(ok) == res["n"] and abs(sum(ok) / len(ok) - res["正解率"]) < 1e-9, "保存した正解率と合いません"
    return ok


def compare(model: str) -> None:
    """1 つのモデルの表・符号検定・プロンプトの長さごとの正解率を表示する。"""
    cfg = load_config(path_of(SOURCES[model]))[0]
    pairs = [json.loads(x) for x in path_of(f"data/lesson11b_data/{model}/pref.jsonl").read_text(encoding="utf-8").splitlines()]
    rate = lambda ok: f"{sum(ok)}/{len(ok)} {sum(ok) / len(ok):.1%}"  # noqa: E731
    for task in ("D有", "D無"):
        short, long = {}, {}
        items = [p for p in pairs if p["split"] == "held" and p["task"] == task]
        print(f"\n=== {model} {task} ===")
        for label, name in SETTINGS.items():
            r = load(model, "long", name)[task]
            short[label] = correct(task, items, load(model, "dpo", name)["gen"][task], cfg)
            long[label] = correct(task, r["items"], r, cfg)
            print(f"{label}: 短い {rate(short[label])} | 長い {rate(long[label])} | 合計 {rate(short[label] + long[label])}")
            if task == "D有":
                order = sorted(range(len(r["items"])), key=lambda i: r["items"][i]["tokens"])
                size = len(order) // NUM_BINS
                bins = [order[k * size:(k + 1) * size] for k in range(NUM_BINS)]
                print("   長さごとの正解率 " + "  ".join(f"{r['items'][b[0]]['tokens']}〜{r['items'][b[-1]]['tokens']}トークン {sum(long[label][i] for i in b) / size:.1%}" for b in bins))
        for a, b in COMPARE:
            print(f"{a} → {b}: 短い {sign_test(short[a], short[b])} | 長い {sign_test(long[a], long[b])} | 合計 {sign_test(short[a] + long[a], short[b] + long[b])}")
    items = [p for p in pairs if p["split"] == "held" and p["task"] == "D有"]
    for a, b in SHORT_ONLY.get(model, []):
        ok = [correct("D有", items, load(model, "dpo", n)["gen"]["D有"], cfg) for n in (a, b)]
        print(f"短い条文だけ D有 {a}({rate(ok[0])}) → {b}({rate(ok[1])}): {sign_test(*ok)}")


def main() -> None:
    """2 つのモデルの比較を表示する。"""
    log.info("比較 開始")
    try:
        for model in SOURCES:
            compare(model)
    except (OSError, KeyError, AssertionError):
        log.exception("比較 失敗(結果のファイルがないか、中身が合いません)")
        raise
    log.info("比較 終了")


if __name__ == "__main__":
    main()
