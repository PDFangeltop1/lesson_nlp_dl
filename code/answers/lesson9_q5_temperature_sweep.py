"""第9回 応用5:温度を変えて、一致率・多様性・対数確率・繰り返しのトレードオフを調べる。
実行方法:review_nlp_dl フォルダで。1 回に 1 つの温度を回し(同時に回してよい)、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson9_q5_temperature_sweep.py --config dir_lesson_nlp_dl/configs/lesson9_answers/q5/temp0.2.yaml
    (temp0.5.yaml、temp0.8.yaml、temp1.0.yaml、temp1.5.yaml も同じように回す)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson9_q5_temperature_sweep.py     # まとめ
結果は data/lesson9_answers_results/q5/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson9_decoding as d  # noqa: E402  講義の関数をそのまま使う
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.minigpt import load_model  # noqa: E402
from common.cfg.decoding import generate, repeat_rate, distinct, match_rate, avg_logprob  # noqa: E402  第9回の部品

LOG_FLAG = False                            # avg_logprob の途中経過を表示しない

CONFIG_DIR = CONFIGS_DIR / "lesson9_answers/q5"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ
LOG_FLAG = False                            # avg_logprob の途中経過を表示しない


def sample(model, stoi, prompt: str, temperature: float, cfg) -> list[list[int]]:
    """1つの書き出しから、温度つきサンプリングで NUM_SAMPLES 本生成する。"""
    ids = [stoi.get(c, 0) for c in prompt]
    batch = torch.tensor([ids] * cfg.generation.num_samples)
    return generate(model, batch, dict(kind="sample", temperature=temperature), cfg.generation.gen_chars, stoi["\n"])


def evaluate(model, stoi, itos, articles, temperature: float, cfg) -> dict:
    """学習の条文で、一致率・多様性・対数確率・繰り返しの平均を計算する。"""
    dec = lambda ids: "".join(itos[i] for i in ids)
    NGRAM, TARGET_CHARS = cfg.generation.ngram, cfg.articles.target_chars
    torch.manual_seed(cfg.seed)
    match, dist, lp, rep = [], [], [], []
    for prompt, truth in articles["学習"]:
        gens = sample(model, stoi, prompt, temperature, cfg)
        texts = [dec(x) for x in gens]
        match += [match_rate(t, truth, TARGET_CHARS) for t in texts]
        rep += [repeat_rate(t, NGRAM) for t in texts]
        dist.append(distinct(texts, NGRAM))
        lp += [avg_logprob(model, [stoi.get(c, 0) for c in prompt], x, LOG_FLAG) for x in gens]
    mean = lambda xs: sum(xs) / len(xs)
    return dict(match=mean(match), dist=mean(dist), lp=mean(lp), rep=mean(rep))


def check_phase(model, stoi, itos, articles, cfg) -> None:
    """温度がとても低いとき、サンプリングの結果が greedy とほぼ同じになることを確かめる(基礎1の確認)。"""
    dec = lambda ids: "".join(itos[i] for i in ids)
    prompt, _ = articles["学習"][0]
    ids = torch.tensor([[stoi.get(c, 0) for c in prompt]])
    greedy = dec(generate(model, ids, dict(kind="greedy"), cfg.generation.gen_chars, stoi["\n"])[0])
    TINY_T = cfg.tiny_t
    torch.manual_seed(cfg.seed)
    texts = [dec(x) for x in sample(model, stoi, prompt, TINY_T, cfg)]
    same = sum(t == greedy for t in texts)
    print(f"[確認] T={TINY_T} のサンプル {same}/{len(texts)} 本が greedy と一致")
    assert same == len(texts), "低温のサンプリングが greedy と一致しない"
    print("[確認] OK")


def visualize(rows: dict, cfg) -> None:
    """温度ごとの指標を表にし、一致率と多様性を棒で並べる。"""
    BAR_WIDTH = cfg.bar_width
    print(f"\n学習の条文 {cfg.articles.num_articles} 個 × 各 {cfg.generation.num_samples} 本")
    print(f"{'温度':>5}{'一致率':>8}{'多様性':>8}{'対数確率':>9}{'繰り返し':>9}   一致率(#) と 多様性(=)")
    for t, r in rows.items():
        bar_m = "#" * round(r["match"] * BAR_WIDTH)
        bar_d = "=" * round(r["dist"] * BAR_WIDTH)
        print(f"{t:>5}{r['match']:>8.1%}{r['dist']:>8.2f}{r['lp']:>9.3f}{r['rep']:>9.2f}   {bar_m}\n{'':>42}{bar_d}")


def main() -> None:
    """--config があれば 1 つの温度で測って保存し、なければ保存した結果をまとめて表にする"""
    if "--config" not in sys.argv:
        results = sorted(load_results(results_dir_of(CONFIG_DIR)).values(), key=lambda r: r["temperature"])
        if results:
            from common.config import Settings  # noqa: E402  表の見出しの数字だけを使う
            visualize({r["temperature"]: r for r in results}, Settings(results[0]["table_cfg"]))
        return
    cfg, run_dir = setup()
    model, vocab, _ = load_model(cfg, path_of(cfg.paths.models_dir) / cfg.model_path)
    model.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    articles = d.load_articles(cfg)
    with torch.no_grad():
        check_phase(model, stoi, vocab, articles, cfg)
        row = evaluate(model, stoi, vocab, articles, cfg.temperature, cfg)
    visualize({cfg.temperature: row}, cfg)
    table_cfg = {"bar_width": cfg.bar_width, "articles": {"num_articles": cfg.articles.num_articles},
                 "generation": {"num_samples": cfg.generation.num_samples}}
    save_result(run_dir, {"temperature": cfg.temperature, **row, "table_cfg": table_cfg})


if __name__ == "__main__":
    main()
