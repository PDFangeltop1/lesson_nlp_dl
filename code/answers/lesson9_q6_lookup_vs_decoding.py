"""第9回 応用6:第九条の書き出しに対して、デコーディングの方法を変えても誤りが直らないこと、
条番号のキーワード検索と照合なら防げることを確かめる。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson9_decoding as d  # noqa: E402  講義の関数をそのまま使う

g = d.g
ARTICLE = "第九条"                 # 試す条番号(検証データの条文)
PROMPT_BODY = "成年被後見人の法律行"   # 書き出しの本文(講義の実験3と同じ)
BEAM_WIDTHS = [1, 4, 8]            # 試すビームの幅
TEMPS = [0.2, 0.8]                 # 試す温度
VERIFY_THRESHOLD = 0.9             # 生成と条文の一致率がこれ未満なら「根拠と一致しない」とする
SHOW_CHARS = 40                    # 表示する文字数


def lookup(lines: list[str], article: str) -> str | None:
    """条番号の完全一致で条文の本文を取り出す(キーワード検索)。"""
    for l in lines:
        head, _, body = l.partition(" ")
        if head == article:
            return body
    return None


def verify(generated: str, source: str) -> float:
    """生成した文が、根拠の条文の本文と先頭から何割一致するか。"""
    return d.match_rate(generated, source, min(len(source), d.TARGET_CHARS))


def check_phase(lines: list[str]) -> None:
    """検索が条番号どおりに条文を返すこと、存在しない条番号では None を返すことを確かめる。"""
    body = lookup(lines, ARTICLE)
    assert body is not None and body.startswith(PROMPT_BODY), body
    assert lookup(lines, "第九千九百九十九条") is None
    assert re.fullmatch(r"第.+条", ARTICLE)
    print(f"[確認] OK:検索で {ARTICLE} の本文が取れる(「{body[:20]}…」)")


def visualize(model, stoi, itos, lines: list[str]) -> None:
    """方法ごとの生成を、検索した本物の条文と照合して表示する。"""
    dec = lambda ids: "".join(itos[i] for i in ids)
    body = lookup(lines, ARTICLE)
    truth = body[len(PROMPT_BODY):]
    pid = [stoi.get(c, 0) for c in f"{ARTICLE} {PROMPT_BODY}"]
    nl = stoi["\n"]
    outs = {}
    for w in BEAM_WIDTHS:
        outs[f"ビーム 幅{w}" + ("(=greedy)" if w == 1 else "")] = dec(
            d.beam_search(model, torch.tensor([pid]), d.GEN_CHARS, w, nl, False))
    for t in TEMPS:
        torch.manual_seed(d.SEED)
        outs[f"温度 {t}"] = dec(d.generate(model, torch.tensor([pid]), dict(kind="sample", temperature=t),
                                         d.GEN_CHARS, nl)[0])
    print(f"\n本物の {ARTICLE}: {PROMPT_BODY}{truth[:SHOW_CHARS]}")
    print(f"{'方法':<16}{'照合':>6}  判定        生成した続き")
    for name, text in outs.items():
        r = verify(text, truth)
        verdict = "OK        " if r >= VERIFY_THRESHOLD else "根拠と不一致"
        print(f"{name:<16}{r:>6.0%}  {verdict}  {text[:SHOW_CHARS]}")
    print(f"{'検索(条番号)':<16}{verify(truth, truth):>6.0%}  OK          {truth[:SHOW_CHARS]}")


def main() -> None:
    model, vocab, _ = g.load_model()
    model.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    lines = g.TXT_PATH.read_text(encoding="utf-8").splitlines()
    check_phase(lines)
    with torch.no_grad():
        visualize(model, stoi, vocab, lines)


if __name__ == "__main__":
    main()
