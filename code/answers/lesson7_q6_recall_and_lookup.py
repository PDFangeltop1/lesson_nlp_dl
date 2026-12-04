"""確認問題 応用6:(a) 学習済みモデルは第541条を「覚えて」いるのか、(b) 条番号で本文を引く仕組み。

講義の学習済みモデルを使う。学習はしないので check_phase() と visualize() だけを呼ぶ。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402

TARGETS = ["第五百四十一条", "第七百九条", "第九十条"]  # 調べる条(すべて学習データ側)
HEAD_CHARS = 10          # 本文の最初の何文字を「書き出し」として別に集計するか
GEN_CHARS = 40           # greedy で生成する文字数
QUERY = "民法541条の要件は?"  # (b) の質問例
DIGITS = "〇一二三四五六七八九"
UNITS = [(1000, "千"), (100, "百"), (10, "十")]


def to_kanji(n: int) -> str:
    """算用数字を条番号の漢数字にする(例:541 → 五百四十一)。1〜9999 に対応。"""
    out = ""
    for v, u in UNITS:
        q, n = divmod(n, v)
        if q:
            out += ("" if q == 1 else DIGITS[q]) + u
    return out + (DIGITS[n] if n else "")


def lookup(query: str, lines: list[str]) -> str | None:
    """質問から「〇〇条」の番号を取り出し、その条の本文を完全一致で探す(キーワード検索)。"""
    m = re.search(r"(\d+)条", query)
    if not m:
        return None
    head = f"第{to_kanji(int(m.group(1)))}条 "
    return next((l for l in lines if l.startswith(head)), None)


@torch.no_grad()
def char_losses(model, vocab, line: str) -> torch.Tensor:
    """1つの条を(前に改行を付けて)入力し、各文字の予測損失を返す。"""
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([[stoi.get(c, 0) for c in ("\n" + line)[:g.BLOCK_SIZE + 1]]])
    logits, _ = model(ids[:, :-1])
    return F.cross_entropy(logits[0], ids[0, 1:], reduction="none")


def check_phase():
    """各条について、条番号部分・本文の書き出し・本文の残りの損失と、greedy 生成を調べる。"""
    model, vocab, _ = g.load_model()
    model.eval()
    lines = g.TXT_PATH.read_text(encoding="utf-8").splitlines()
    rows = []
    for t in TARGETS:
        line = next(l for l in lines if l.startswith(t + " "))
        loss = char_losses(model, vocab, line)
        n = len(t) + 1                                  # 条番号と空白の文字数
        stoi = {c: i for i, c in enumerate(vocab)}
        idx = torch.tensor([[stoi[c] for c in t + " "]])
        out = model.generate(idx, GEN_CHARS, temperature=1.0, top_k=1)[0].tolist()
        rows.append((t, line, loss[:n].mean().item(), loss[n:n + HEAD_CHARS].mean().item(),
                     loss[n + HEAD_CHARS:].mean().item(), "".join(vocab[i] for i in out)))
    return rows, lookup(QUERY, lines)


def visualize(rows, found) -> None:
    """結果を表示する。"""
    print(f"{'条':<10} {'条番号部分':>8} {'本文の最初10字':>12} {'本文の残り':>8}  (平均損失 nats/文字)")
    for t, _, a, b, c, _ in rows:
        print(f"{t:<10} {a:>8.3f} {b:>12.3f} {c:>8.3f}")
    print("\ngreedy 生成(温度なし・最も確率の高い文字だけ)と本物")
    for t, line, *_, gen in rows:
        print(f"  生成: {gen}")
        print(f"  本物: {line[:len(gen)]}")
    print(f"\n(b) 「{QUERY}」→ キーワード検索の結果:\n  {found}")


def main() -> None:
    """確認と表示を実行する。"""
    visualize(*check_phase())


if __name__ == "__main__":
    main()
