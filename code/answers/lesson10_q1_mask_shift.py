"""第10回 基礎1:損失マスクのずれを、正しい版と書き間違えた版で比べ、学習前の確認で見つける。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lecture"))
import lesson10_sft as s  # noqa: E402

# ==================== 設定 ====================
PROMPT = "質問 第九条の条文は。回答 "          # 問題文のプロンプト(14 文字)
ANSWER = "成年被後見人の法律行為は、取り消すことができる。\n"  # 民法9条本文の前半(問題の例と同じ書き出し)
SHOW_CHARS = 8                                   # 表示するときに見る文字数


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
    return [s.IGNORE] * n_prompt + y[n_prompt:]


def target_text(y: list[int], itos: dict) -> str:
    """y から IGNORE を除き、損失がかかる文字列に戻す。"""
    return "".join(itos[t] for t in y if t != s.IGNORE)


def check_phase(stoi: dict, itos: dict) -> None:
    """(a)(b)(c) を確かめる。"""
    print(f"プロンプトの長さ: {len(PROMPT)} 文字")
    _, y_ok = s.encode_example(PROMPT, ANSWER, stoi, mask_prompt=True)
    y_ok = [t for t in y_ok.tolist()]
    first = next(k for k, t in enumerate(y_ok) if t != s.IGNORE)
    print(f"(a) 正しい版で最初に損失がかかる位置: y[{first}] = 「{itos[y_ok[first]]}」")

    y_ng = encode_wrong(PROMPT, ANSWER, stoi)
    first_ng = next(k for k, t in enumerate(y_ng) if t != s.IGNORE)
    print(f"(b) 書き間違えた版で最初に損失がかかる位置: y[{first_ng}] = 「{itos[y_ng[first_ng]]}」")

    for name, y in [("正しい版", y_ok), ("書き間違えた版", y_ng)]:
        got = target_text(y, itos)
        ok = got == ANSWER
        print(f"(c) {name}: 損失がかかる文字列「{got[:SHOW_CHARS]}…」 回答と一致: {ok}")


def visualize() -> None:
    """今回は図を作らない(結果は表示のみ)。"""


def main() -> None:
    """確認を実行する。"""
    stoi, itos = make_stoi(PROMPT + ANSWER)
    check_phase(stoi, itos)
    visualize()


if __name__ == "__main__":
    main()
