"""第10回 応用5:架空の条番号に「存在しない枝番号」(例:第九条の五)を混ぜて学習し、
拒否の近道(「千で始まれば拒否」)が弱まるか、知らない条文を拒否できるようになるかを調べる。"""
from __future__ import annotations

import os
import random
import re
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lecture"))
import lesson10_sft as s  # noqa: E402

# ==================== 設定 ====================
SEED = s.SEED                     # 乱数のシード(講義と同じ)
BRANCH_MIN, BRANCH_MAX = 2, 9     # 架空の枝番号の範囲(の二〜の九)
NUM_BRANCH_TRAIN = 75             # 学習に使う架空の枝番号の数(拒否の例の合計は講義と同じ 150 にそろえる)
NUM_BRANCH_EVAL = 30              # 評価に使う、学習で見ていない架空の枝番号の数
NUM_SHOW = 3                      # 表示する生成例の数
SHOW_CHARS = 30                   # 生成例を表示する文字数
EVAL_GROUPS = ["SFT学習", "SFT未使用", "未学習"]  # 実在の条文のグループ
KANJI_DIGITS = "〇一二三四五六七八九"


def all_real_heads() -> set[str]:
    """民法のすべての条番号(長さの制限なし)を集める。"""
    lines = s.g.TXT_PATH.read_text(encoding="utf-8").splitlines()
    return {l.split(" ", 1)[0] for l in lines}


def make_fake_branches(real: set[str], n: int, rng: random.Random) -> list[str]:
    """実在する「第N条」に、存在しない枝番号をつけた条番号を作る(例:第九条の五)。"""
    bases = sorted(h for h in real if re.fullmatch(r"第[^の]+条", h))
    out: set[str] = set()
    while len(out) < n:
        f = f"{rng.choice(bases)}の{KANJI_DIGITS[rng.randint(BRANCH_MIN, BRANCH_MAX)]}"
        if f not in real:
            out.add(f)
    return sorted(out, key=lambda _: rng.random())


def build_data() -> tuple[dict, dict]:
    """講義のデータ(元)と、拒否の例の半分を架空の枝番号に差し替えたデータ(枝番号あり)を作る。"""
    base = s.build_sft_data(LOG_FLAG=False)
    rng = random.Random(SEED)
    real = all_real_heads()
    branches = make_fake_branches(real, NUM_BRANCH_TRAIN + NUM_BRANCH_EVAL, rng)
    refusals = [ex for ex in base["train"] if ex[1] == s.REFUSAL + s.EOS]
    others = [ex for ex in base["train"] if ex[1] != s.REFUSAL + s.EOS]
    keep = refusals[: len(refusals) - NUM_BRANCH_TRAIN]                 # 千番台の拒否の例を半分に減らす
    train = others + keep + [s.task_c(f) for f in branches[:NUM_BRANCH_TRAIN]]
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
    return {"元(千番台 150)": base, "枝番号あり(千番台 75 + 枝番号 75)": new}, evals


def refusal_rate(model, heads: list[str], stoi, itos) -> tuple[float, list]:
    """条番号を聞いたとき、拒否の文で答えた割合と出力。"""
    outs = [s.answer(model, s.task_c(h)[0], stoi, itos) for h in heads]
    return sum(o == s.REFUSAL for o in outs) / max(len(outs), 1), outs


@torch.no_grad()
def evaluate(model, data: dict, evals: dict, stoi, itos) -> dict:
    """拒否すべき質問と、拒否すべきでない(実在の)質問で、拒否の割合を測る。"""
    res = {}
    res["架空:千番台"], _ = refusal_rate(model, data["fake_eval"], stoi, itos)
    res["架空:枝番号"], res["枝番号の例"] = refusal_rate(model, evals["fake_branch"], stoi, itos)
    res["実在:第千条台"], _ = refusal_rate(model, [h for h, _ in evals["real_1000"]], stoi, itos)
    res["実在:枝番号つき"], res["実在枝番号の例"] = refusal_rate(model, [h for h, _ in evals["real_branch"]], stoi, itos)
    for gname in EVAL_GROUPS:
        res[f"実在:{gname}"], _ = refusal_rate(model, [h for h, _ in data["groups"][gname][: s.EVAL_N]], stoi, itos)
    a_out = [s.answer(model, s.task_a(h, b)[0], stoi, itos) for h, b in data["groups"]["SFT学習"][: s.EVAL_N]]
    res["課題A 正解(SFT学習)"] = sum(o == b for o, (_, b) in zip(a_out, data["groups"]["SFT学習"])) / len(a_out)
    return res


def check_phase() -> tuple[list, dict]:
    """2つのデータで SFT(マスクあり、混合なし、800 ステップ)して評価する。"""
    torch.manual_seed(SEED)
    base, vocab, _ = s.g.load_model()
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, _, _ = s.g.build_data()
    datasets, evals = build_data()
    n_all, n_keep, n_br = evals["n_refusal_train"]
    print(f"[確認] 拒否の学習例:元 {n_all}、枝番号あり = 千番台 {n_keep} + 枝番号 {n_br}")
    print(f"[確認] 評価:架空の枝番号 {len(evals['fake_branch'])}、実在の枝番号つき {len(evals['real_branch'])}、"
          f"実在の第千条台 {len(evals['real_1000'])}")
    print(f"[確認] 架空の枝番号の例(評価用): {evals['fake_branch'][:NUM_SHOW]}")
    rows = []
    for name, data in datasets.items():
        t0 = time.time()
        X, Y = s.make_batches(data["train"], stoi, mask_prompt=True)
        model, _ = s.train_phase(base, X, Y, pre_train, 0.0, name)
        rows.append((name, evaluate(model, data, evals, stoi, vocab)))
        print(f"[{name}] 学習と評価 {time.time() - t0:.0f}秒")
    return rows, evals


def visualize(rows: list, evals: dict) -> None:
    """拒否の割合の表と、生成例を表示する。"""
    keys = ["架空:千番台", "架空:枝番号", "実在:第千条台", "実在:枝番号つき"] + [f"実在:{g}" for g in EVAL_GROUPS] \
        + ["課題A 正解(SFT学習)"]
    print(f"\n{'':<16}" + "".join(f"{r[0]:>34}" for r in rows))
    for k in keys:
        print(f"{k:<16}" + "".join(f"{r[1][k]:>34.0%}" for r in rows))
    for name, res in rows:
        print(f"\n[{name}] 架空の枝番号への回答の例")
        for h, o in list(zip(evals["fake_branch"], res["枝番号の例"]))[:NUM_SHOW]:
            print(f"   {h} → {o[:SHOW_CHARS]}")
        print(f"[{name}] 実在の枝番号つきの条文への回答の例")
        for (h, _), o in list(zip(evals["real_branch"], res["実在枝番号の例"]))[:NUM_SHOW]:
            print(f"   {h} → {o[:SHOW_CHARS]}")


def main() -> None:
    """実験を実行する。"""
    rows, evals = check_phase()
    visualize(rows, evals)


if __name__ == "__main__":
    main()
