"""補講10c:4 つのオープンモデルで同じ SFT をした結果を、モデルを横に並べて比べる(学習はしない。数秒)。

補講10c の 4 つのモデル(Qwen は補講10b)の結果(result.json)を読むだけ。学習と評価は lesson10b_open_lm_sft.py で、1 回 1 設定ずつ済ませてある。

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10c_compare_models.py

どの結果を使うか(MODELS)は、実験の条件ではなく「どの実行の結果を表に載せるか」なので、ここに書く。
- llm-jp 440m の混合は 5b_mask_mix_skip(5_mask_mix は MPS の異常な勾配で止まり、結果なし)
- llm-jp 150m の混合は 5c_mask_mix_cpu(MPS の 5b_mask_mix_skip は学習が壊れたので、CPU で回し直した)
- Sarashina の 4_mask・5_mask_mix は、AdamW を fused で学習した(1〜3 とは計算の順番が少し違う)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import path_of  # noqa: E402

log = logging.getLogger(__name__)

# モデル → (結果のフォルダ, {設定: 結果のサブフォルダ})
MODELS = {
    "Qwen 0.5B":   ("data/lesson10b_results/qwen_sft",
                    {"事前学習のみ": "1_base", "Instruct版": "2_instruct", "マスクなし": "3_nomask",
                     "マスクあり": "4_mask", "混合": "5_mask_mix"}),
    "llm-jp 440m": ("data/lesson10c_results",
                    {"事前学習のみ": "1_base", "Instruct版": "2_instruct", "マスクなし": "3_nomask",
                     "マスクあり": "4_mask", "混合": "5b_mask_mix_skip", "D文脈なし": "6_nomask_no_d_ctx"}),
    "Sarashina":   ("data/lesson10c_results/sarashina",
                    {"事前学習のみ": "1_base", "Instruct版": "2_instruct", "マスクなし": "3_nomask",
                     "マスクあり": "4_mask", "混合": "5_mask_mix"}),
    "llm-jp 150m": ("data/lesson10c_results/llmjp_150m",
                    {"事前学習のみ": "1_base", "Instruct版": "2_instruct", "マスクなし": "3_nomask",
                     "マスクあり": "4_mask", "混合": "5c_mask_mix_cpu"}),
}
SETTINGS = ["事前学習のみ", "Instruct版", "マスクなし", "マスクあり", "混合"]
RATE_ROWS = ["A/SFT学習", "B/SFT学習", "D有/SFT未使用", "D有/未学習", "D無/SFT未使用",
             "C/架空 第千番台", "C/架空 枝番号", "A/実在の枝番号(SFT未使用)"]
W = 13   # 表の列の幅


def load_all() -> dict[str, dict[str, dict]]:
    """全モデル・全設定の result.json を読む。{モデル: {設定: 保存した内容}}。ない結果は飛ばして知らせる。"""
    out = {}
    for model, (folder, runs) in MODELS.items():
        out[model] = {}
        for setting, sub in runs.items():
            p = path_of(f"{folder}/{sub}/result.json")
            if p.exists():
                out[model][setting] = json.loads(p.read_text(encoding="utf-8"))
            else:
                log.warning("結果がありません: %s", p)
    return out


def cell(v, fmt: str) -> str:
    """表の 1 つのます。値がなければ「—」。"""
    return f"{'—' if v is None else format(v, fmt):>{W}}"


def show_model_info(res: dict) -> None:
    """モデルの版と、SFT の学習の時間・計算し直しの回数を表示する。"""
    print("=== SFT の学習(時間(分)/ 計算し直しの回数 / 最後 50 ステップの損失)===")
    print(f"{'モデル':<14}" + "".join(f"{s:>{W}}" for s in SETTINGS[2:]))
    for model, runs in res.items():
        row = f"{model:<14}"
        for s in SETTINGS[2:]:
            t = runs.get(s, {}).get("train") or {}
            text = "—" if not t else f"{t['sec'] / 60:.1f}/{t['retries']}/{t['last']:.2f}"
            row += f"{text:>{W}}"
        print(row)


def show_rate(res: dict, setting: str) -> None:
    """1 つの設定について、課題ごとの正解率をモデルを横に並べて表示する。"""
    print(f"\n=== 正解率:{setting}(各 30 問)===")
    print(f"{'課題/グループ':<26}" + "".join(f"{m:>{W}}" for m in res))
    for row in RATE_ROWS:
        line = f"{row:<26}"
        for model in res:
            r = res[model].get(setting)
            line += cell(None if r is None else r["result"]["rate"][row] * 100, ".0f")
        print(line)


def show_loss(res: dict) -> None:
    """正解の本文の損失(課題A)と、破滅的忘却の損失を、モデル × 設定で表示する。"""
    for title, get in [("正解の本文の損失 A/SFT学習", lambda r: r["gold_loss"]["A/SFT学習"]),
                       ("正解の本文の損失 A/SFT未使用", lambda r: r["gold_loss"]["A/SFT未使用"]),
                       ("破滅的忘却:青空文庫の損失", lambda r: r["forget"])]:
        print(f"\n=== {title}(トークンあたり。モデルどうしはトークナイザが違うので直接は比べない)===")
        print(f"{'モデル':<14}" + "".join(f"{s:>{W}}" for s in SETTINGS))
        for model, runs in res.items():
            print(f"{model:<14}" + "".join(cell(get(runs[s]["result"]) if s in runs else None, ".3f") for s in SETTINGS))


def main() -> None:
    """結果を読み、学習の様子・正解率・損失の表を表示する。"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info("開始")
    res = load_all()
    show_model_info(res)
    for s in ["事前学習のみ", "Instruct版", "マスクなし", "マスクあり", "混合"]:
        show_rate(res, s)
    show_loss(res)
    log.info("終了")


if __name__ == "__main__":
    main()
