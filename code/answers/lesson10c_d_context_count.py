"""補講10c の材料:マスクなしが課題A に強いのは、課題D の文脈で条文の本文を何度も学習するからか(学習なしで数える)。

課題A/SFT学習 の評価の 30 条について、
- 学習データの課題D(630 例)の文脈に、その条文(「条番号 本文」の行)が何回出るか
- 各モデルのマスクなし・マスクありの評価の出力で、課題A に正解したか
を並べる。仮説が正しければ、よく出る条文ほどマスクなしで正解する。

実行方法:review_nlp_dl フォルダで(モデルは使わない。数秒)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10c_d_context_count.py
結果は data/lesson10c_analysis/d_context_count.json に保存する。記録は notes/mask_d_context.md。
"""
from __future__ import annotations

import json
import logging
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import path_of  # noqa: E402
from common.config import load_config  # noqa: E402
from common.cfg.legal_sft import build_sft_data_abcd, task_kind  # noqa: E402
from common.cfg.legal_eval import score  # noqa: E402

CONFIG = "configs/lesson10c/3_nomask.yaml"     # データの作り方(どのモデルの YAML でも data・sft・seed は同じ)
RUNS = {"Qwen(10b)": "data/lesson10b_results/qwen_sft/{}/result.json",
        "llm-jp 440m(10c)": "data/lesson10c_results/{}/result.json",
        "Sarashina": "data/lesson10c_results/sarashina/{}/result.json",
        "llm-jp 150m": "data/lesson10c_results/llmjp_150m/{}/result.json"}
SETTINGS = ["3_nomask", "4_mask"]
OUT = "data/lesson10c_analysis/d_context_count.json"
log = logging.getLogger(__name__)


def count_in_d(head: str, body: str, d_prompts: list[str]) -> int:
    """課題D のプロンプトの文脈に、「条番号 本文」の行が出る回数。"""
    return sum(p.count(f"{head} {body}\n") for p in d_prompts)


def main() -> None:
    """数えて、モデルごとに正誤と並べ、表示と保存をする。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info("開始")
    cfg = load_config(path_of(CONFIG))[0]
    data = build_sft_data_abcd(cfg)                    # 学習のときと同じ乱数で作り直す
    ev = data["eval"]["A/SFT学習"]
    d_prompts = [p for p, a in data["train"] if task_kind(p, a, cfg) in ("D有", "D無")]
    counts = [count_in_d(h, b, d_prompts) for _, (_, h, b) in ev]
    all_counts = [count_in_d(h, b, d_prompts) for h, b in data["groups"]["SFT学習"]]
    print(f"課題D の学習例 {len(d_prompts)}。評価の 30 条の出現回数 {counts}(平均 {statistics.mean(counts):.2f})")
    print(f"SFT学習 の全 {len(all_counts)} 条の分布 {dict(sorted({k: all_counts.count(k) for k in all_counts}.items()))}")
    res = {"counts": counts, "heads": [h for _, (_, h, _) in ev], "models": {}}
    for name, pat in RUNS.items():
        for s in SETTINGS:
            p = path_of(pat.format(s))
            if not p.exists():
                print(f"{name} {s}: 結果なし"); continue
            outs = json.loads(p.read_text(encoding="utf-8"))["result"]["outputs"]["A/SFT学習"]
            ok = [score("A", h, b, o, cfg) for (_, (_, h, b)), o in zip(ev, outs)]
            low = sum(o for c, o in zip(counts, ok) if c <= 3); high = sum(o for c, o in zip(counts, ok) if c >= 4)
            n_low = sum(c <= 3 for c in counts)
            c1 = [c for c, o in zip(counts, ok) if o]; c0 = [c for c, o in zip(counts, ok) if not o]
            m = lambda x: round(statistics.mean(x), 2) if x else None
            print(f"{name} {s}: 正解 {sum(ok)}/30  1〜3回 {low}/{n_low}  4〜7回 {high}/{30 - n_low}  "
                  f"平均回数 正解 {m(c1)} 外れ {m(c0)}")
            res["models"][f"{name} {s}"] = {"ok": ok, "low": [low, n_low], "high": [high, 30 - n_low],
                                            "mean_ok": m(c1), "mean_ng": m(c0)}
    out = path_of(OUT); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info(f"終了。保存先 {out}")


if __name__ == "__main__":
    main()
