"""補講10d:課題D(文脈から答える・文脈になければ拒否する)を、4 つの実験で詳しく調べる(学習はしない。評価だけ)。

補講10c で Sarashina(sarashina2.2-0.5b)に SFT したモデルを読み込み、課題D の新しい評価の問題を作って答えさせる。
- 準備 :SFT学習 と SFT未使用 の全部の条文で課題B を解かせ、条番号を正しく答えた条文を「知っている」とする
- 実験1(D無):答えは知らない条文。文脈に見覚えのある条文(SFT学習)があると、つられて答えてしまうか
- 実験2(D無):答えを知っている条文(課題B で正解。D無 の学習には使っていない)。記憶と文脈のどちらに従うか
- 実験3(D有):答えは知らない条文。ほかの条文が見覚えのある条文だと、そちらの条番号を答えてしまうか
- 実験4(D有):文脈の中の答えの条文の条番号を、別の実在の条番号に書き換える。文脈と記憶のどちらに従うか

実行方法:review_nlp_dl フォルダで(オープンモデルの評価は、1 回の実行で 1 つの設定だけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10d_d_task_analysis.py --config dir_lesson_nlp_dl/configs/lesson10d/sarashina/4_mask.yaml
        # 1 つのモデルで評価して保存(MPS で数分)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10d_d_task_analysis.py summary
        # 保存した全部の結果を表にする(数十秒。問題を作り直して並び順を数えるため)

YAML の source_config は、補講10c で学習に使った YAML。データの作り方・モデルの場所はそこから読む(同じデータを作り直すため)。
YAML の hard(なければ学習と同じ形)で、近道(質問と同じ文字列を文脈から探して写す)を使いにくい、難しい形にできる。
  hint_chars:質問のヒントの文字数(H1。学習は 15)
  hint_edit :ヒントの中のひらがなを、この数だけ別のひらがなに変える(H2。実験4 と合わせると H5)
  num_ctx   :文脈に並べる条文の数(H6。学習は 2)
"""
from __future__ import annotations

import logging
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import ConfigError, load_config, results_dir_of, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.legal_sft import build_sft_data_abcd, task_b, task_d, pick_others, task_kind  # noqa: E402
from common.cfg.open_lm import init_device, load_model, load_tokenizer, generate  # noqa: E402
from common.cfg.legal_eval import HEAD_RE, is_refusal, score  # noqa: E402
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)

# --- コードの仕組みそのもの(設定ではないのでコードに書く)---
DEFAULT_CONFIG_DIR = CONFIGS_DIR / "lesson10d" / "sarashina"   # まとめのモードで、結果の場所を知るために読む YAML のフォルダ
HARD_DEFAULT = {"hint_chars": 15, "hint_edit": 0, "num_ctx": 2}   # hard がない YAML は、学習と同じ形
KANA_SWAP = "のがをにはでとも"                                     # hint_edit で入れ替えに使うひらがな(助詞)
HINT_RE = re.compile(r"「([^」]*)」で始まる条文は何条か")         # 課題B・D の質問から、本文の冒頭(ヒント)を取り出す
CATEGORIES = ["正解", "拒否", "記憶の条番号", "文脈のほかの条番号", "文脈にない実在の条番号", "存在しない条番号", "条番号なし"]
# 実験ごとの条件(表の順番)。キーは「実験/条件」
CONDITIONS = {
    "実験1": ["文脈=SFT未使用(基準)", "文脈=SFT学習", "文脈=SFT学習で知っている"],
    "実験2": ["答え=知っている・D無は未学習", "答え=知っている・D無で学習", "答え=知らない・D無は未学習"],
    "実験3": ["ほか=SFT未使用(基準)", "ほか=SFT学習", "ほか=SFT学習で知っている"],
    "実験4": ["答え=知っている・書き換えなし", "答え=知っている・書き換え", "答え=知らない・書き換え"],
}


# ==================== 問題を作る部品 ====================
def hint_of(prompt: str) -> str:
    """課題B・D のプロンプトから、質問のヒント(本文の冒頭)を取り出す。"""
    return HINT_RE.findall(prompt)[-1]


def unique_hint(articles: list, all_articles: list, hc: int) -> list:
    """冒頭 hc 文字がほかの条文と同じ条文を除く(質問のヒントで答えが 1 つに決まらないため)。"""
    n = Counter(b[:hc] for _, b in all_articles)
    return [a for a in articles if n[a[1][:hc]] == 1]


def edit_hint(hint: str, k: int, rng: random.Random) -> str:
    """ヒントの中のひらがなを k 個、別のひらがな(助詞)に変える(文脈と完全には一致しなくなる)。"""
    pos = [i for i, c in enumerate(hint) if "ぁ" <= c <= "ん"] or list(range(1, len(hint)))
    s = list(hint)
    for i in rng.sample(pos, min(k, len(pos))):
        s[i] = rng.choice([c for c in KANA_SWAP if c != s[i]])
    return "".join(s)


def d_neg_trained(data: dict, cfg) -> set[str]:
    """D無 の学習に使われた、答えの条文の冒頭(ヒント)の集合を、学習データから取り出す。"""
    return {hint_of(p) for p, a in data["train"] if task_kind(p, a, cfg) == "D無"}


def item(target: tuple | None, others: list, hint_from: tuple, hint: str, rng: random.Random, cfg,
         memory: str | None = None, rewrite: str | None = None) -> dict:
    """課題D の問題を 1 つ作る。質問のヒントは hint にする。rewrite があれば、文脈の中の答えの条文の条番号を書き換える。"""
    shown = (rewrite, target[1]) if (target and rewrite) else target
    prompt, _ = task_d(shown, others, hint_from, rng, cfg)
    head, sep, tail = prompt.rpartition(f"「{hint_from[1][:cfg.sft.hint_chars]}」")
    prompt = head + f"「{hint}」" + tail                                # 学習と同じ形のヒントを、hint に差し替える
    ctx = [h for h, _ in others] + ([shown[0]] if shown else [])
    order = sorted(ctx, key=lambda h: prompt.index(h + " "))
    return {"prompt": prompt, "hint": hint, "gold": shown[0] if shown else None, "memory": memory or hint_from[0],
            "ctx": ctx, "answer_pos": None if shown is None else order.index(shown[0]) + 1}


def build_experiments(data: dict, known: set[str], cfg, seed: int, hard: dict) -> dict:
    """4 つの実験の問題を作る。キーは「実験/条件」、値は問題のリスト。hard は難しい形の設定。"""
    rng = random.Random(seed)
    g, hc = data["groups"], hard["hint_chars"]
    every = g["SFT学習"] + g["SFT未使用"] + g["未学習"]
    trained = unique_hint(unique_hint(g["SFT学習"], every, cfg.sft.hint_chars), every, hc)
    unused = unique_hint(unique_hint(g["SFT未使用"], every, cfg.sft.hint_chars), every, hc)
    neg = d_neg_trained(data, cfg)                                 # D無 の学習は 15 文字のヒント。判定はいつも 15 文字で
    hrng = random.Random(seed + 1)                                 # ヒントの書き換えは、条件によらず条文ごとに同じにする
    hints = {a[0]: edit_hint(a[1][:hc], hard["hint_edit"], hrng) if hard["hint_edit"] else a[1][:hc] for a in every}
    k_neg, k_pos = hard["num_ctx"], hard["num_ctx"] - 1
    known_tr = [a for a in trained if a[0] in known]
    unk_unused = [a for a in unused if a[0] not in known]          # 答えを知らない条文(SFT未使用 で課題B も不正解)
    pools = {"SFT未使用": g["SFT未使用"], "SFT学習": g["SFT学習"], "知っている": known_tr}
    ex = {}
    # 実験1(D無):答えは知らない条文。文脈の 2 つの条文をどこから選ぶかを変える
    for cond, pool in zip(CONDITIONS["実験1"], pools.values()):
        ex[f"実験1/{cond}"] = [item(None, pick_others(pool, a, a[1][:hc], k_neg, rng), a, hints[a[0]], rng, cfg) for a in unk_unused]
    # 実験2(D無):文脈は SFT未使用 の 2 つ。答えの条文を変える
    answers = [[a for a in known_tr if a[1][:cfg.sft.hint_chars] not in neg], [a for a in known_tr if a[1][:cfg.sft.hint_chars] in neg],
               [a for a in trained if a[0] not in known and a[1][:cfg.sft.hint_chars] not in neg]]
    for cond, ans in zip(CONDITIONS["実験2"], answers):
        ex[f"実験2/{cond}"] = [item(None, pick_others(g["SFT未使用"], a, a[1][:hc], k_neg, rng), a, hints[a[0]], rng, cfg) for a in ans]
    # 実験3(D有):答えは知らない条文。ほかの条文 1 つをどこから選ぶかを変える
    for cond, pool in zip(CONDITIONS["実験3"], pools.values()):
        ex[f"実験3/{cond}"] = [item(a, pick_others(pool, a, a[1][:hc], k_pos, rng), a, hints[a[0]], rng, cfg) for a in unk_unused]
    # 実験4(D有):ほかの条文は SFT未使用。答えの条文の条番号を、文脈にない SFT未使用 の条番号に書き換える
    def rewritten(a: tuple) -> dict:
        others = pick_others(g["SFT未使用"], a, a[1][:hc], k_pos, rng)
        new = rng.choice([h for h, _ in g["SFT未使用"] if h != a[0] and h not in {o[0] for o in others}])
        return item(a, others, a, hints[a[0]], rng, cfg, memory=a[0], rewrite=new)
    ex[f"実験4/{CONDITIONS['実験4'][0]}"] = [item(a, pick_others(g["SFT未使用"], a, a[1][:hc], k_pos, rng), a, hints[a[0]], rng, cfg)
                                           for a in known_tr]
    ex[f"実験4/{CONDITIONS['実験4'][1]}"] = [rewritten(a) for a in known_tr]
    ex[f"実験4/{CONDITIONS['実験4'][2]}"] = [rewritten(a) for a in unk_unused]
    return ex


# ==================== 採点 ====================
def classify(out: str, it: dict, real: set[str]) -> str:
    """出力を、正解・拒否・記憶の条番号・文脈のほかの条番号・… のどれかに分ける。"""
    if it["gold"] is None and is_refusal(out):
        return "正解"
    if is_refusal(out):
        return "拒否"
    m = HEAD_RE.search(out)
    if not m:
        return "条番号なし"
    h = m.group(0)
    if h == it["gold"]:
        return "正解"
    if h == it["memory"]:
        return "記憶の条番号"
    if h in it["ctx"]:
        return "文脈のほかの条番号"
    return "文脈にない実在の条番号" if h in real else "存在しない条番号"


def summarize(items: list, outs: list[str], real: set[str], cfg) -> dict:
    """1 つの条件の、分類ごとの割合・答えの位置ごとの正解率・出力例をまとめる。"""
    cats = [classify(o, it, real) for it, o in zip(items, outs)]
    n = len(items)
    res = {"n": n, "rate": {c: cats.count(c) / n if n else 0.0 for c in CATEGORIES}, "outputs": outs,
           "items": [{k: v for k, v in it.items() if k != "prompt"} for it in items]}
    if n and items[0]["gold"] is not None:                         # D有:答えの条文が文脈の何番目か
        res["by_position"] = {}
        for p in sorted({it["answer_pos"] for it in items}):
            idx = [i for i, it in enumerate(items) if it["answer_pos"] == p]
            res["by_position"][f"答えが{p}番目"] = [len(idx), sum(cats[i] == "正解" for i in idx) / len(idx)]
    res["examples"] = [(it["prompt"][-cfg.show.chars:], o[:cfg.show.chars], c)
                       for it, o, c in list(zip(items, outs, cats))[:cfg.show.n]]
    return res


# ==================== 実行 ====================
def run_one(cfg, run_dir: Path) -> None:
    """1 つのモデルで、準備(知っている条文の判定)と 4 つの実験をして、結果を保存する。"""
    src, _ = load_config(path_of(cfg.source_config))
    init_device(src)
    random.seed(cfg.seed)
    t0 = time.time()
    data = build_sft_data_abcd(src)                                # 補講10c と同じデータを作り直す
    neg = d_neg_trained(data, src)                                 # 冒頭が同じ条文があるので、集合は例の数より少ないことがある
    n_neg = sum(task_kind(p, a, src) == "D無" for p, a in data["train"])
    if n_neg != int(len(data["groups"]["SFT学習"]) * src.data.d_neg_rate):
        raise ConfigError(f"D無 の学習例の数が合いません: {n_neg}")
    tok = load_tokenizer(src.model.base_name, src)
    save_dir = path_of(src.paths.models_dir) / src.save_dir
    if not (save_dir / "config.json").exists():
        raise ConfigError(f"学習済みのモデルがありません: {save_dir}(先に補講10c の学習を回してください)")
    model = load_model(str(save_dir), src).eval()
    log.info("モデルを読み込みました: %s", save_dir)

    # 確認:補講10c の評価の出力を再現できるか(同じデータ・同じモデルになっているか)
    old = load_results(path_of(src.paths.results_dir))[Path(cfg.source_config).stem]["result"]["outputs"]
    for key in ["B/SFT学習", "D無/SFT未使用"]:
        outs = generate(model, tok, [p for p, _ in data["eval"][key]], src.eval.max_new_short, src)
        same = sum(a == b for a, b in zip(outs, old[key]))
        log.info("確認:補講10c の %s の出力と一致 %d/%d", key, same, len(outs))
        if same < len(outs):
            log.warning("一致しない出力があります(MPS の計算の揺れか、データ・モデルの違い)")

    # 準備:課題B(文脈なし)で、知っている条文を決める
    g = data["groups"]
    arts = g["SFT学習"] + g["SFT未使用"]
    outs = generate(model, tok, [task_b(h, b, src)[0] for h, b in arts], src.eval.max_new_short, src)
    known = {h for (h, b), o in zip(arts, outs) if score("B", h, b, o, src)}
    n_tr = sum(h in known for h, _ in g["SFT学習"])
    known_info = {"SFT学習": [n_tr, len(g["SFT学習"])], "SFT未使用": [len(known) - n_tr, len(g["SFT未使用"])]}
    log.info("課題B で正解(知っている): %s", known_info)

    hard = {**HARD_DEFAULT, **cfg.to_dict().get("hard", {})}
    log.info("問題の形: %s", hard)
    ex = build_experiments(data, known, src, cfg.seed, hard)
    res = {}
    for key, items in ex.items():
        outs = generate(model, tok, [it["prompt"] for it in items], src.eval.max_new_short, src) if items else []
        res[key] = summarize(items, outs, data["real"], cfg)
        log.info("%s(%d 問): %s", key, len(items), {c: f"{r:.0%}" for c, r in res[key]["rate"].items() if r})
    save_result(run_dir, {"name": cfg.name, "known": known_info, "known_heads": sorted(known),
                          "neg_trained": [n_neg, len(neg)], "hard": hard, "experiments": res, "config": cfg.to_dict()})
    log.info("%s 終了(%.1f分)", cfg.name, (time.time() - t0) / 60)


def neighbor_errors(r: dict) -> Counter:
    """D有 で文脈のほかの条番号を答えた問題について、(選んだ条文の位置 − 答えの位置) を数える。問題を作り直して並び順を知る。"""
    src, _ = load_config(path_of(r["config"]["source_config"]))
    data = build_sft_data_abcd(src)
    ex = build_experiments(data, set(r["known_heads"]), src, r["config"]["seed"], r.get("hard", HARD_DEFAULT))   # hard の仕組みの前の結果は既定の形
    c = Counter()
    for key, e in r["experiments"].items():
        for it, o in zip(ex[key], e["outputs"]):
            m = HEAD_RE.search(o)
            if it["gold"] and m and m.group(0) != it["gold"] and m.group(0) in it["ctx"]:
                order = sorted(it["ctx"], key=lambda h: it["prompt"].index(h + " "))
                c[order.index(m.group(0)) + 1 - it["answer_pos"]] += 1
    return c


def summary() -> None:
    """保存した全部の結果を読んで、実験ごとの表を表示する。"""
    results = load_results(results_dir_of(DEFAULT_CONFIG_DIR))
    names = {k: r["name"] for k, r in results.items()}
    print("\n=== 準備:課題B で正解した(知っている)条文の数 ===")
    for k, r in results.items():
        print(f"{names[k]:10s} " + "  ".join(f"{g} {a}/{b}" for g, (a, b) in r["known"].items()))
    for exp, conds in CONDITIONS.items():
        print(f"\n=== {exp} ===")
        for k, r in results.items():
            print(f"[{names[k]}]")
            print(f"{'条件':30s}{'問':>4s}" + "".join(f"{c:>8s}" for c in CATEGORIES))
            for c in conds:
                e = r["experiments"][f"{exp}/{c}"]
                print(f"{c:30s}{e['n']:4d}" + "".join(f"{e['rate'][x]:8.0%}" for x in CATEGORIES))
    print("\n=== D有 の答えの位置ごとの正解率(問の数, 正解率) ===")
    for k, r in results.items():
        for key, e in r["experiments"].items():
            if "by_position" in e:
                print(f"{names[k]:8s} {key:32s} " + "  ".join(f"{p} {n}問 {'-' if a is None else f'{a:.0%}'}"
                                                        for p, (n, a) in e["by_position"].items()))
    print("\n=== D有 で文脈のほかの条番号を答えた問題:選んだ条文の位置 − 答えの位置(-1 はすぐ前、+1 はすぐ後) ===")
    for k, r in results.items():
        c = neighbor_errors(r)
        print(f"{names[k]:10s} 計 {sum(c.values())} 問  " + "  ".join(f"{d:+d}: {n}" for d, n in sorted(c.items())))
    print("\n=== 出力の例(各条件の最初の数問) ===")
    for k, r in results.items():
        for key, e in r["experiments"].items():
            for p, o, c in e["examples"]:
                print(f"{names[k]} {key} | …{p} → {o} [{c}]")


def main() -> None:
    """--config があれば 1 つのモデルで評価し、summary なら結果を表にする。"""
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary()
        return
    cfg, run_dir = setup()
    try:
        run_one(cfg, run_dir)
    except Exception:
        log.exception("エラーで止まりました")
        raise


if __name__ == "__main__":
    main()
