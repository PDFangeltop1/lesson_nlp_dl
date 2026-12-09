"""第9回 応用4:ビームの幅を 1/2/4/8 と変えて、一致率と対数確率を比べる。幅 1 が greedy と同じかも確かめる。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson9_decoding as d  # noqa: E402  講義の関数をそのまま使う

g = d.g
WIDTHS = [1, 2, 4, 8]          # 試すビームの幅
LOG_FLAG = False               # beam_search の途中経過を表示しない


def run_beam(model, stoi, articles, split: str, width: int) -> list[list[int]]:
    """各条文の書き出しからビームサーチで生成する。"""
    nl = stoi["\n"]
    return [d.beam_search(model, torch.tensor([[stoi.get(c, 0) for c in p]]), d.GEN_CHARS, width, nl, LOG_FLAG)
            for p, _ in articles[split]]


def run_greedy(model, stoi, articles, split: str) -> list[list[int]]:
    """各条文の書き出しから greedy で生成する(講義の generate を使う)。"""
    nl = stoi["\n"]
    return [d.generate(model, torch.tensor([[stoi.get(c, 0) for c in p]]), dict(kind="greedy"), d.GEN_CHARS, nl)[0]
            for p, _ in articles[split]]


def check_phase(model, stoi, articles) -> None:
    """幅 1 のビームサーチが、すべての条文で greedy と同じ文字列を出すかを確かめる。"""
    for split in ["学習", "検証"]:
        b1 = run_beam(model, stoi, articles, split, 1)
        gr = run_greedy(model, stoi, articles, split)
        same = sum(x == y for x, y in zip(b1, gr))
        print(f"[確認] {split}:幅1 と greedy が一致した条文 {same}/{len(gr)}")
        assert same == len(gr), "幅1 が greedy と一致しない"
    print("[確認] OK:幅 1 のビームサーチは greedy と同じ")


def visualize(model, stoi, itos, articles) -> None:
    """幅ごとに、一致率(学習・検証)、平均対数確率、生成の長さ、時間を表にする。"""
    dec = lambda ids: "".join(itos[i] for i in ids)
    print(f"\n{'幅':>4}{'一致率(学習)':>12}{'一致率(検証)':>12}{'対数確率(学習)':>14}{'平均の長さ':>10}{'時間':>8}")
    for w in WIDTHS:
        t0 = time.time()
        row = {}
        for split in ["学習", "検証"]:
            gens = run_beam(model, stoi, articles, split, w)
            row[split] = sum(d.match_rate(dec(x), t, d.TARGET_CHARS)
                             for x, (_, t) in zip(gens, articles[split])) / len(gens)
            if split == "学習":
                lp = sum(d.avg_logprob(model, [stoi.get(c, 0) for c in p], x, LOG_FLAG)
                         for x, (p, _) in zip(gens, articles[split])) / len(gens)
                length = sum(len(x) for x in gens) / len(gens)
        print(f"{w:>4}{row['学習']:>12.1%}{row['検証']:>12.1%}{lp:>14.3f}{length:>10.1f}{time.time() - t0:>7.1f}秒")


def main() -> None:
    torch.manual_seed(d.SEED)
    model, vocab, _ = g.load_model()
    model.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    articles = d.load_articles(vocab)
    with torch.no_grad():
        check_phase(model, stoi, articles)
        visualize(model, stoi, vocab, articles)


if __name__ == "__main__":
    main()
