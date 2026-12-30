"""課題D(文脈から答える・文脈になければ拒否する)の問題を作り、出力を分ける部品(cfg 版)。

入っている部品(すべて 初出:補講10d lesson10d_d_task_analysis.py。2026-12-29 に補講11b でも使うため common へ移した。中身は変えていない):
  難しい形   HARD_DEFAULT、KANA_SWAP、hint_of、unique_hint、edit_hint
  問題       d_neg_trained、known_by_task_b、item
  分類       CATEGORIES、classify

難しい形(YAML の hard。書かない項目は学習と同じ形):
  hint_chars:質問のヒントの文字数(H1。学習は 15)
  hint_edit :ヒントの中のひらがなを、この数だけ別のひらがなに変える(H2。文脈の条番号の書き換えと合わせると H5)
  num_ctx   :文脈に並べる条文の数(H6。学習は 2)
"""
from __future__ import annotations

import random
import re
from collections import Counter

from common.cfg.legal_sft import task_b, task_d, task_kind
from common.cfg.legal_eval import HEAD_RE, is_refusal, score
from common.cfg.open_lm import generate

HARD_DEFAULT = {"hint_chars": 15, "hint_edit": 0, "num_ctx": 2}   # hard がない YAML は、学習と同じ形
KANA_SWAP = "のがをにはでとも"                                     # hint_edit で入れ替えに使うひらがな(助詞)
HINT_RE = re.compile(r"「([^」]*)」で始まる条文は何条か")         # 課題B・D の質問から、本文の冒頭(ヒント)を取り出す
CATEGORIES = ["正解", "拒否", "記憶の条番号", "文脈のほかの条番号", "文脈にない実在の条番号", "存在しない条番号", "条番号なし"]


def hint_of(prompt: str) -> str:
    """課題B・D のプロンプトから、質問のヒント(本文の冒頭)を取り出す。"""
    return HINT_RE.findall(prompt)[-1]


def unique_hint(articles: list, all_articles: list, hc: int) -> list:
    """冒頭 hc 文字がほかの条文と同じ条文を除く(質問のヒントで答えが 1 つに決まらないため)。"""
    n = Counter(b[:hc] for _, b in all_articles)
    return [a for a in articles if n[a[1][:hc]] == 1]


def edit_hint(hint: str, k: int, rng: random.Random) -> str:
    """ヒントの中のひらがなを k 個、別のひらがな(助詞)に変える(文脈と完全には一致しなくなる)。"""
    pos = [i for i, c in enumerate(hint) if "ぁ" <= c <= "ん"] or list(range(1, len(hint)))
    s = list(hint)
    for i in rng.sample(pos, min(k, len(pos))):
        s[i] = rng.choice([c for c in KANA_SWAP if c != s[i]])
    return "".join(s)


def d_neg_trained(data: dict, cfg) -> set[str]:
    """D無 の学習に使われた、答えの条文の冒頭(ヒント)の集合を、学習データから取り出す。"""
    return {hint_of(p) for p, a in data["train"] if task_kind(p, a, cfg) == "D無"}


def known_by_task_b(model, tok, articles: list, cfg) -> set[str]:
    """文脈なしの課題B で条番号を正しく答えた条文(「知っている」条文)の条番号の集合を返す。"""
    outs = generate(model, tok, [task_b(h, b, cfg)[0] for h, b in articles], cfg.eval.max_new_short, cfg)
    return {h for (h, b), o in zip(articles, outs) if score("B", h, b, o, cfg)}


def item(target: tuple | None, others: list, hint_from: tuple, hint: str, rng: random.Random, cfg,
         memory: str | None = None, rewrite: str | None = None) -> dict:
    """課題D の問題を 1 つ作る。質問のヒントは hint にする。rewrite があれば、文脈の中の答えの条文の条番号を書き換える。"""
    shown = (rewrite, target[1]) if (target and rewrite) else target
    prompt, _ = task_d(shown, others, hint_from, rng, cfg)
    head, sep, tail = prompt.rpartition(f"「{hint_from[1][:cfg.sft.hint_chars]}」")
    prompt = head + f"「{hint}」" + tail                                # 学習と同じ形のヒントを、hint に差し替える
    ctx = [h for h, _ in others] + ([shown[0]] if shown else [])
    order = sorted(ctx, key=lambda h: prompt.index(h + " "))
    return {"prompt": prompt, "hint": hint, "gold": shown[0] if shown else None, "memory": memory or hint_from[0],
            "ctx": ctx, "answer_pos": None if shown is None else order.index(shown[0]) + 1}


def classify(out: str, it: dict, real: set[str]) -> str:
    """出力を、正解・拒否・記憶の条番号・文脈のほかの条番号・… のどれかに分ける。"""
    if it["gold"] is None and is_refusal(out):
        return "正解"
    if is_refusal(out):
        return "拒否"
    m = HEAD_RE.search(out)
    if not m:
        return "条番号なし"
    h = m.group(0)
    if h == it["gold"]:
        return "正解"
    if h == it["memory"]:
        return "記憶の条番号"
    if h in it["ctx"]:
        return "文脈のほかの条番号"
    return "文脈にない実在の条番号" if h in real else "存在しない条番号"
