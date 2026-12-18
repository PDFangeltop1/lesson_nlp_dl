"""第10回 基礎1:損失マスクのずれを、正しい版と書き間違えた版で比べ、学習前の確認で見つける。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10_q1_mask_shift.py --config dir_lesson_nlp_dl/configs/lesson10_answers/q1/mask_shift.yaml
結果は data/lesson10_answers_results/q1/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402
from common.cfg.legal_sft import IGNORE, encode_example  # noqa: E402  第10回の部品



def make_stoi(text: str) -> tuple[dict, dict]:
    """この例の文字だけで、文字→ID と ID→文字の表を作る(ID 0 は PAD 用に空ける)。"""
    chars = sorted(set(text))
    stoi = {c: i + 1 for i, c in enumerate(chars)}
    return stoi, {i: c for c, i in stoi.items()}


def encode_wrong(prompt: str, answer: str, stoi: dict) -> list[int]:
    """問題(b)の書き間違い:y = [IGNORE] * n_prompt + y[n_prompt:]。"""
    ids = [stoi[c] for c in prompt + answer]
    y = ids[1:]
    n_prompt = len(prompt)
    return [IGNORE] * n_prompt + y[n_prompt:]


def target_text(y: list[int], itos: dict) -> str:
    """y から IGNORE を除き、損失がかかる文字列に戻す。"""
    return "".join(itos[t] for t in y if t != IGNORE)


def check_phase(stoi: dict, itos: dict, cfg) -> dict:
    """(a)(b)(c) を確かめる。"""
    PROMPT, ANSWER, SHOW_CHARS = cfg.prompt, cfg.answer, cfg.show_chars
    out = {}
    print(f"プロンプトの長さ: {len(PROMPT)} 文字")
    _, y_ok = encode_example(PROMPT, ANSWER, stoi, True, cfg)
    y_ok = [t for t in y_ok.tolist()]
    first = next(k for k, t in enumerate(y_ok) if t != IGNORE)
    print(f"(a) 正しい版で最初に損失がかかる位置: y[{first}] = 「{itos[y_ok[first]]}」")

    y_ng = encode_wrong(PROMPT, ANSWER, stoi)
    first_ng = next(k for k, t in enumerate(y_ng) if t != IGNORE)
    print(f"(b) 書き間違えた版で最初に損失がかかる位置: y[{first_ng}] = 「{itos[y_ng[first_ng]]}」")

    for name, y in [("正しい版", y_ok), ("書き間違えた版", y_ng)]:
        got = target_text(y, itos)
        ok = got == ANSWER
        print(f"(c) {name}: 損失がかかる文字列「{got[:SHOW_CHARS]}…」 回答と一致: {ok}")
        out[name] = {"target": got, "match": ok}
    out["first_ok"], out["first_wrong"] = first, first_ng
    return out


def visualize() -> None:
    """今回は図を作らない(結果は表示のみ)。"""


def main() -> None:
    """確認を実行して保存する。"""
    cfg, run_dir = setup()
    stoi, itos = make_stoi(cfg.prompt + cfg.answer)
    save_result(run_dir, check_phase(stoi, itos, cfg))
    visualize()


if __name__ == "__main__":
    main()
