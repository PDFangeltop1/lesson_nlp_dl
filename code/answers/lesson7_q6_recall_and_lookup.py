"""確認問題 応用6:(a) 学習済みモデルは第541条を「覚えて」いるのか、(b) 条番号で本文を引く仕組み。

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson7_q6_recall_and_lookup.py --config dir_lesson_nlp_dl/configs/lesson7_answers/q6/recall.yaml

講義の学習済みモデルを使う。学習はしないので check_phase() と visualize() だけを呼ぶ。
結果は data/lesson7_answers_results/q6/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.minigpt import load_model  # noqa: E402
from common.config import setup  # noqa: E402
from common.paths import path_of  # noqa: E402
from common.results import save_result  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第7回のファイルと同じログの形
DIGITS = "〇一二三四五六七八九"   # 漢数字(設定ではなく、決まった文字)
UNITS = [(1000, "千"), (100, "百"), (10, "十")]   # 位(設定ではなく、決まった文字)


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
    ids = torch.tensor([[stoi.get(c, 0) for c in ("\n" + line)[:model.block_size + 1]]])
    logits, _ = model(ids[:, :-1])
    return F.cross_entropy(logits[0], ids[0, 1:], reduction="none")


def check_phase(cfg):
    """各条について、条番号部分・本文の書き出し・本文の残りの損失と、greedy 生成を調べる。"""
    model, vocab, _ = load_model(cfg, path_of(cfg.paths.models_dir) / cfg.model_path)
    model.eval()
    lines = path_of(cfg.paths.law_txt).read_text(encoding="utf-8").splitlines()
    rows = []
    for t in cfg.targets:
        line = next(l for l in lines if l.startswith(t + " "))
        loss = char_losses(model, vocab, line)
        n = len(t) + 1                                  # 条番号と空白の文字数
        stoi = {c: i for i, c in enumerate(vocab)}
        idx = torch.tensor([[stoi[c] for c in t + " "]])
        out = model.generate(idx, cfg.gen_chars, temperature=1.0, top_k=1)[0].tolist()
        rows.append((t, line, loss[:n].mean().item(), loss[n:n + cfg.head_chars].mean().item(),
                     loss[n + cfg.head_chars:].mean().item(), "".join(vocab[i] for i in out)))
    return rows, lookup(cfg.query, lines)


def visualize(rows, found, query: str) -> None:
    """結果を表示する。"""
    print(f"{'条':<10} {'条番号部分':>8} {'本文の最初10字':>12} {'本文の残り':>8}  (平均損失 nats/文字)")
    for t, _, a, b, c, _ in rows:
        print(f"{t:<10} {a:>8.3f} {b:>12.3f} {c:>8.3f}")
    print("\ngreedy 生成(温度なし・最も確率の高い文字だけ)と本物")
    for t, line, *_, gen in rows:
        print(f"  生成: {gen}")
        print(f"  本物: {line[:len(gen)]}")
    print(f"\n(b) 「{query}」→ キーワード検索の結果:\n  {found}")


def main() -> None:
    """確認と表示を実行し、結果を保存する。"""
    cfg, run_dir = setup()
    rows, found = check_phase(cfg)
    visualize(rows, found, cfg.query)
    save_result(run_dir, {"rows": [{"article": t, "loss_number": a, "loss_head": b, "loss_rest": c, "greedy": gen}
                                   for t, _, a, b, c, gen in rows], "lookup": found})


if __name__ == "__main__":
    main()
