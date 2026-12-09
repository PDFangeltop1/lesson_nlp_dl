"""第9回 応用5:温度を変えて、一致率・多様性・対数確率・繰り返しのトレードオフを調べる。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson9_decoding as d  # noqa: E402  講義の関数をそのまま使う

g = d.g
TEMPERATURES = [0.2, 0.5, 0.8, 1.0, 1.5]   # 試す温度
TINY_T = 0.01                               # 確認用:ほぼ greedy になるはずの温度
LOG_FLAG = False                            # avg_logprob の途中経過を表示しない
BAR_WIDTH = 30                              # 表の横に描く棒の最大の長さ


def sample(model, stoi, prompt: str, temperature: float) -> list[list[int]]:
    """1つの書き出しから、温度つきサンプリングで NUM_SAMPLES 本生成する。"""
    ids = [stoi.get(c, 0) for c in prompt]
    batch = torch.tensor([ids] * d.NUM_SAMPLES)
    return d.generate(model, batch, dict(kind="sample", temperature=temperature), d.GEN_CHARS, stoi["\n"])


def evaluate(model, stoi, itos, articles, temperature: float) -> dict:
    """学習の条文で、一致率・多様性・対数確率・繰り返しの平均を計算する。"""
    dec = lambda ids: "".join(itos[i] for i in ids)
    torch.manual_seed(d.SEED)
    match, dist, lp, rep = [], [], [], []
    for prompt, truth in articles["学習"]:
        gens = sample(model, stoi, prompt, temperature)
        texts = [dec(x) for x in gens]
        match += [d.match_rate(t, truth, d.TARGET_CHARS) for t in texts]
        rep += [d.repeat_rate(t, d.NGRAM) for t in texts]
        dist.append(d.distinct(texts, d.NGRAM))
        lp += [d.avg_logprob(model, [stoi.get(c, 0) for c in prompt], x, LOG_FLAG) for x in gens]
    mean = lambda xs: sum(xs) / len(xs)
    return dict(match=mean(match), dist=mean(dist), lp=mean(lp), rep=mean(rep))


def check_phase(model, stoi, itos, articles) -> None:
    """温度がとても低いとき、サンプリングの結果が greedy とほぼ同じになることを確かめる(基礎1の確認)。"""
    dec = lambda ids: "".join(itos[i] for i in ids)
    prompt, _ = articles["学習"][0]
    ids = torch.tensor([[stoi.get(c, 0) for c in prompt]])
    greedy = dec(d.generate(model, ids, dict(kind="greedy"), d.GEN_CHARS, stoi["\n"])[0])
    torch.manual_seed(d.SEED)
    texts = [dec(x) for x in sample(model, stoi, prompt, TINY_T)]
    same = sum(t == greedy for t in texts)
    print(f"[確認] T={TINY_T} のサンプル {same}/{len(texts)} 本が greedy と一致")
    assert same == len(texts), "低温のサンプリングが greedy と一致しない"
    print("[確認] OK")


def visualize(rows: dict) -> None:
    """温度ごとの指標を表にし、一致率と多様性を棒で並べる。"""
    print(f"\n学習の条文 {d.NUM_ARTICLES} 個 × 各 {d.NUM_SAMPLES} 本")
    print(f"{'温度':>5}{'一致率':>8}{'多様性':>8}{'対数確率':>9}{'繰り返し':>9}   一致率(#) と 多様性(=)")
    for t, r in rows.items():
        bar_m = "#" * round(r["match"] * BAR_WIDTH)
        bar_d = "=" * round(r["dist"] * BAR_WIDTH)
        print(f"{t:>5}{r['match']:>8.1%}{r['dist']:>8.2f}{r['lp']:>9.3f}{r['rep']:>9.2f}   {bar_m}\n{'':>42}{bar_d}")


def main() -> None:
    model, vocab, _ = g.load_model()
    model.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    articles = d.load_articles(vocab)
    with torch.no_grad():
        check_phase(model, stoi, vocab, articles)
        rows = {t: evaluate(model, stoi, vocab, articles, t) for t in TEMPERATURES}
    visualize(rows)


if __name__ == "__main__":
    main()
