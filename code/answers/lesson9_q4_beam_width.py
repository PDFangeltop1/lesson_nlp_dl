"""第9回 応用4:ビームの幅を 1/2/4/8 と変えて、一致率と対数確率を比べる。幅 1 が greedy と同じかも確かめる。
実行方法:review_nlp_dl フォルダで。1 回に 1 つの幅を回し(同時に回してよい)、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson9_q4_beam_width.py --config dir_lesson_nlp_dl/configs/lesson9_answers/q4/width1.yaml
    (width2.yaml、width4.yaml、width8.yaml も同じように回す)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson9_q4_beam_width.py     # まとめ
結果は data/lesson9_answers_results/q4/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson9_decoding as d  # noqa: E402  講義の関数をそのまま使う
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.minigpt import load_model  # noqa: E402
from common.cfg.decoding import generate, beam_search, match_rate, avg_logprob  # noqa: E402  第9回の部品

LOG_FLAG = False               # beam_search の途中経過を表示しない

CONFIG_DIR = CONFIGS_DIR / "lesson9_answers/q4"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ
LOG_FLAG = False               # beam_search の途中経過を表示しない


def run_beam(model, stoi, articles, split: str, width: int, cfg) -> list[list[int]]:
    """各条文の書き出しからビームサーチで生成する。"""
    nl = stoi["\n"]
    return [beam_search(model, torch.tensor([[stoi.get(c, 0) for c in p]]), cfg.gen_chars, width, nl, LOG_FLAG)
            for p, _ in articles[split]]


def run_greedy(model, stoi, articles, split: str, cfg) -> list[list[int]]:
    """各条文の書き出しから greedy で生成する(講義の generate を使う)。"""
    nl = stoi["\n"]
    return [generate(model, torch.tensor([[stoi.get(c, 0) for c in p]]), dict(kind="greedy"), cfg.gen_chars, nl)[0]
            for p, _ in articles[split]]


def check_phase(model, stoi, articles, cfg) -> None:
    """幅 1 のビームサーチが、すべての条文で greedy と同じ文字列を出すかを確かめる。"""
    for split in ["学習", "検証"]:
        b1 = run_beam(model, stoi, articles, split, 1, cfg)
        gr = run_greedy(model, stoi, articles, split, cfg)
        same = sum(x == y for x, y in zip(b1, gr))
        print(f"[確認] {split}:幅1 と greedy が一致した条文 {same}/{len(gr)}")
        assert same == len(gr), "幅1 が greedy と一致しない"
    print("[確認] OK:幅 1 のビームサーチは greedy と同じ")


def measure(model, stoi, itos, articles, cfg) -> dict:
    """この幅で、一致率(学習・検証)、平均対数確率、生成の長さ、時間を測る。"""
    dec = lambda ids: "".join(itos[i] for i in ids)
    w, t0, row = cfg.width, time.time(), {"width": cfg.width}
    for split in ["学習", "検証"]:
        gens = run_beam(model, stoi, articles, split, w, cfg)
        row[split] = sum(match_rate(dec(x), t, cfg.articles.target_chars)
                         for x, (_, t) in zip(gens, articles[split])) / len(gens)
        if split == "学習":
            row["lp"] = sum(avg_logprob(model, [stoi.get(c, 0) for c in p], x, LOG_FLAG)
                            for x, (p, _) in zip(gens, articles[split])) / len(gens)
            row["length"] = sum(len(x) for x in gens) / len(gens)
    row["seconds"] = time.time() - t0
    return row


def visualize(rows: list[dict]) -> None:
    """幅ごとに、一致率(学習・検証)、平均対数確率、生成の長さ、時間を表にする。"""
    print(f"\n{'幅':>4}{'一致率(学習)':>12}{'一致率(検証)':>12}{'対数確率(学習)':>14}{'平均の長さ':>10}{'時間':>8}")
    for r in rows:
        print(f"{r['width']:>4}{r['学習']:>12.1%}{r['検証']:>12.1%}{r['lp']:>14.3f}{r['length']:>10.1f}{r['seconds']:>7.1f}秒")


def main() -> None:
    """--config があれば 1 つの幅で測って保存し、なければ保存した結果をまとめて表にする"""
    if "--config" not in sys.argv:
        rows = sorted(load_results(results_dir_of(CONFIG_DIR)).values(), key=lambda r: r["width"])
        if rows:
            visualize(rows)
        return
    cfg, run_dir = setup()
    torch.manual_seed(cfg.seed)
    model, vocab, _ = load_model(cfg, path_of(cfg.paths.models_dir) / cfg.model_path)
    model.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    articles = d.load_articles(cfg)
    with torch.no_grad():
        check_phase(model, stoi, articles, cfg)
        row = measure(model, stoi, vocab, articles, cfg)
    visualize([row])
    save_result(run_dir, row)


if __name__ == "__main__":
    main()
