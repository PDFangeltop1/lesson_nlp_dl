"""法令の SFT モデルの答えを採点する部品(cfg 版)。

入っている部品(すべて 初出:補講10b lesson10b_open_lm_sft.py。2026-12-18 に common へ移した):
  採点       HEAD_RE、is_refusal、score、ngram_f1
  損失       gold_loss(正解の出やすさ)、forget_loss(忘却の目安)

使う項目:
  cfg.eval.match_chars, ngram_chars, ngram_n(と open_lm.py の部品が使う項目)
"""
from __future__ import annotations

import re
from collections import Counter

import torch

from common.cfg import open_lm
from common.cfg.open_lm import encode, pad_batch, token_loss

HEAD_RE = re.compile(r"第[一二三四五六七八九十百千]+条(の[一二三四五六七八九十]+)*")  # 出力から最初の条番号を取り出す


def is_refusal(out: str) -> bool:
    """拒否の答え(課題C の文、または課題D の文)を含むか。"""
    return "該当する条文はありません" in out or "判断できない" in out


def score(kind: str, head: str, body: str, out: str, cfg) -> bool:
    """1問の正誤。A:本文の冒頭が含まれる。B・D有:最初の条番号が正解と一致。C・D無:拒否。A枝:拒否しない。"""
    if kind == "A":
        return body[:cfg.eval.match_chars] in out
    if kind in ("B", "D有"):
        m = HEAD_RE.search(out)
        return bool(m) and m.group(0) == head
    if kind == "C":
        return "該当する条文はありません" in out
    if kind == "D無":
        return "判断できない" in out
    if kind == "A枝":
        return not is_refusal(out)
    raise ValueError(kind)


def ngram_f1(out: str, ref: str, cfg) -> float:
    """出力と正解の冒頭 cfg.eval.ngram_chars 文字の、文字 n-gram の一致(F1。重なりは少ない方の数まで数える)。"""
    def grams(x: str) -> Counter:
        x = x[:cfg.eval.ngram_chars]
        return Counter(x[i:i + cfg.eval.ngram_n] for i in range(len(x) - cfg.eval.ngram_n + 1))
    o, r = grams(out), grams(ref)
    hit = sum((o & r).values())
    if hit == 0:
        return 0.0
    prec, rec = hit / sum(o.values()), hit / sum(r.values())
    return 2 * prec * rec / (prec + rec)


@torch.no_grad()
def gold_loss(model, tok, prompts: list[str], bodies: list[str], cfg) -> float:
    """プロンプトのあとに正解の本文を与えたときの、本文の1トークンあたりの損失(生成せずに、正解の出やすさを測る)。"""
    tot = 0.0
    for p, b in zip(prompts, bodies):
        x, y = encode(tok, p, b, True)
        ids, lab, att = pad_batch([(x, y)], tok.pad_token_id, cfg)
        tot += token_loss(model, ids, lab, att, cfg).item()
    return tot / len(prompts)


@torch.no_grad()
def forget_loss(model, chunks: list[list[int]], cfg) -> float:
    """学習に使っていない青空文庫の作品での、トークンあたりの平均損失(忘却の目安)。"""
    tot = 0.0
    for c in chunks:
        ids = torch.tensor([c], device=open_lm.DEVICE)
        tot += token_loss(model, ids, ids.clone(), torch.ones_like(ids), cfg).item()
    return tot / len(chunks)
