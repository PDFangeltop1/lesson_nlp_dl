"""第10回 応用5:架空の条番号に「存在しない枝番号」(例:第九条の五)を混ぜて学習し、
拒否の近道(「千で始まれば拒否」)が弱まるか、知らない条文を拒否できるようになるかを調べる。
実行方法:review_nlp_dl フォルダで。1 回に 1 つの設定を回し(同時に回してよい)、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10_q5_refusal_shortcut.py --config dir_lesson_nlp_dl/configs/lesson10_answers/q5/1_orig.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10_q5_refusal_shortcut.py --config dir_lesson_nlp_dl/configs/lesson10_answers/q5/2_branch.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10_q5_refusal_shortcut.py     # まとめ
結果は data/lesson10_answers_results/q5/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import random
import re
import sys
from pathlib import Path
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson10_sft as s  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.legal_sft import KANJI_DIGITS, task_a, task_c, build_sft_data, make_batches  # noqa: E402  第10回の部品
from common.cfg import data as D  # noqa: E402  このファイルにも build_data があるので、モジュールごと読む
from common.cfg.minigpt import load_model  # noqa: E402

CONFIG_DIR = CONFIGS_DIR / "lesson10_answers/q5"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ
EVAL_GROUPS = ["SFT学習", "SFT未使用", "未学習"]  # 実在の条文のグループ


def all_real_heads(cfg) -> set[str]:
    """民法のすべての条番号(長さの制限なし)を集める。"""
    lines = path_of(cfg.paths.law_txt).read_text(encoding="utf-8").splitlines()
    return {l.split(" ", 1)[0] for l in lines}


def make_fake_branches(real: set[str], n: int, rng: random.Random, cfg) -> list[str]:
    """実在する「第N条」に、存在しない枝番号をつけた条番号を作る(例:第九条の五)。"""
    bases = sorted(h for h in real if re.fullmatch(r"第[^の]+条", h))
    out: set[str] = set()
    while len(out) < n:
        f = f"{rng.choice(bases)}の{KANJI_DIGITS[rng.randint(cfg.branch.min, cfg.branch.max)]}"
        if f not in real:
            out.add(f)
    # 集合(set)をたどる順番は Python を起動するたびに変わる(文字列のハッシュが毎回ランダムなため)。
    # 先に sorted で順番を決めてから混ぜないと、シードを固定しても結果が毎回変わる(2026-12-17 修正。notes/bug_log.md)
    lst = sorted(out)
    rng.shuffle(lst)
    return lst


def build_data(cfg) -> tuple[dict, dict]:
    """講義のデータ(元)と、拒否の例の半分を架空の枝番号に差し替えたデータ(枝番号あり)を作り、
    cfg.use_branches で選んだ方を返す(評価用の質問はどちらも同じ)。"""
    NUM_BRANCH_TRAIN, NUM_BRANCH_EVAL, EOS, REFUSAL = cfg.branch.num_train, cfg.branch.num_eval, cfg.sft.eos, cfg.sft.refusal
    base = build_sft_data(cfg, LOG_FLAG=False)
    rng = random.Random(cfg.seed)
    real = all_real_heads(cfg)
    branches = make_fake_branches(real, NUM_BRANCH_TRAIN + NUM_BRANCH_EVAL, rng, cfg)
    refusals = [ex for ex in base["train"] if ex[1] == REFUSAL + EOS]
    others = [ex for ex in base["train"] if ex[1] != REFUSAL + EOS]
    keep = refusals[: len(refusals) - NUM_BRANCH_TRAIN]                 # 千番台の拒否の例を半分に減らす
    train = others + keep + [task_c(f, cfg) for f in branches[:NUM_BRANCH_TRAIN]]
    rng.shuffle(train)
    new = dict(base, train=train)
    # 評価用:学習で見ていない架空の枝番号と、実在する枝番号の条文(第千条台以外も含む)
    evals = {
        "fake_branch": branches[NUM_BRANCH_TRAIN:],
        "real_branch": [(h, b) for k in ["SFT未使用", "未学習"] for h, b in base["groups"][k] if "条の" in h],
        "real_1000": [(h, b) for k in ["SFT未使用", "未学習"] for h, b in base["groups"][k] if h.startswith("第千")],
        "n_refusal_train": (len(refusals), len(keep), NUM_BRANCH_TRAIN),
    }
    assert not set(evals["fake_branch"]) & real
    return (new if cfg.use_branches else base), evals


def refusal_rate(model, heads: list[str], stoi, itos, cfg) -> tuple[float, list]:
    """条番号を聞いたとき、拒否の文で答えた割合と出力。"""
    outs = [s.answer(model, task_c(h, cfg)[0], stoi, itos, cfg) for h in heads]
    return sum(o == cfg.sft.refusal for o in outs) / max(len(outs), 1), outs


@torch.no_grad()
def evaluate(model, data: dict, evals: dict, stoi, itos, cfg) -> dict:
    """拒否すべき質問と、拒否すべきでない(実在の)質問で、拒否の割合を測る。"""
    EVAL_N = cfg.eval.n
    rr = lambda heads: refusal_rate(model, heads, stoi, itos, cfg)
    res = {}
    res["架空:千番台"], _ = rr(data["fake_eval"])
    res["架空:枝番号"], res["枝番号の例"] = rr(evals["fake_branch"])
    res["実在:第千条台"], _ = rr([h for h, _ in evals["real_1000"]])
    res["実在:枝番号つき"], res["実在枝番号の例"] = rr([h for h, _ in evals["real_branch"]])
    for gname in EVAL_GROUPS:
        res[f"実在:{gname}"], _ = rr([h for h, _ in data["groups"][gname][:EVAL_N]])
    a_out = [s.answer(model, task_a(h, b, cfg)[0], stoi, itos, cfg) for h, b in data["groups"]["SFT学習"][:EVAL_N]]
    res["課題A 正解(SFT学習)"] = sum(o == b for o, (_, b) in zip(a_out, data["groups"]["SFT学習"])) / len(a_out)
    return res


def check_phase(cfg) -> tuple[dict, dict]:
    """このデータで SFT(マスクあり、混合なし、800 ステップ)して評価する。"""
    NUM_SHOW = cfg.num_show
    torch.manual_seed(cfg.seed)
    base, vocab, _ = load_model(cfg, path_of(cfg.paths.models_dir) / cfg.model_path)
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, _, _ = D.build_data(cfg)
    data, evals = build_data(cfg)
    n_all, n_keep, n_br = evals["n_refusal_train"]
    print(f"[確認] 拒否の学習例:元 {n_all}、枝番号あり = 千番台 {n_keep} + 枝番号 {n_br}")
    print(f"[確認] 評価:架空の枝番号 {len(evals['fake_branch'])}、実在の枝番号つき {len(evals['real_branch'])}、"
          f"実在の第千条台 {len(evals['real_1000'])}")
    print(f"[確認] 架空の枝番号の例(評価用): {evals['fake_branch'][:NUM_SHOW]}")
    t0 = time.time()
    X, Y = make_batches(data["train"], stoi, cfg.setting.mask_prompt, cfg)
    model, _ = s.train_phase(base, X, Y, pre_train, cfg)
    res = evaluate(model, data, evals, stoi, vocab, cfg)
    print(f"[{cfg.name}] 学習と評価 {time.time() - t0:.0f}秒")
    show = {"fake_branch": evals["fake_branch"][:NUM_SHOW], "real_branch": [h for h, _ in evals["real_branch"]][:NUM_SHOW]}
    return res, show


def visualize(rows: list, num_show: int, show_chars: int) -> None:
    """拒否の割合の表と、生成例を表示する。rows は (名前, 結果, 表示用の条番号) の並び。"""
    NUM_SHOW, SHOW_CHARS = num_show, show_chars
    keys = ["架空:千番台", "架空:枝番号", "実在:第千条台", "実在:枝番号つき"] + [f"実在:{g}" for g in EVAL_GROUPS] \
        + ["課題A 正解(SFT学習)"]
    print(f"\n{'':<16}" + "".join(f"{r[0]:>34}" for r in rows))
    for k in keys:
        print(f"{k:<16}" + "".join(f"{r[1][k]:>34.0%}" for r in rows))
    for name, res, show in rows:
        print(f"\n[{name}] 架空の枝番号への回答の例")
        for h, o in list(zip(show["fake_branch"], res["枝番号の例"]))[:NUM_SHOW]:
            print(f"   {h} → {o[:SHOW_CHARS]}")
        print(f"[{name}] 実在の枝番号つきの条文への回答の例")
        for h, o in list(zip(show["real_branch"], res["実在枝番号の例"]))[:NUM_SHOW]:
            print(f"   {h} → {o[:SHOW_CHARS]}")


def main() -> None:
    """--config があれば 1 つのデータで学習・評価して保存し、なければ保存した結果をまとめて表にする"""
    if "--config" not in sys.argv:
        rs = list(load_results(results_dir_of(CONFIG_DIR)).values())   # YAML の名前の順(1_orig, 2_branch)
        if rs:
            visualize([(r["name"], r["res"], r["show"]) for r in rs], rs[0]["num_show"], rs[0]["show_chars"])
        return
    cfg, run_dir = setup()
    res, show = check_phase(cfg)
    visualize([(cfg.name, res, show)], cfg.num_show, cfg.show_chars)
    res["枝番号の例"], res["実在枝番号の例"] = res["枝番号の例"][:cfg.num_show], res["実在枝番号の例"][:cfg.num_show]
    save_result(run_dir, {"name": cfg.name, "res": res, "show": show, "num_show": cfg.num_show, "show_chars": cfg.show_chars})


if __name__ == "__main__":
    main()
