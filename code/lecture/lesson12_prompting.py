"""第12回:プロンプトの書き方で、同じモデルの出力がどう変わるかを、ミニGPTで確かめる。

実験1:プロンプトの形式(事前学習の形 / 質問の形 / Few-shot)と、モデル(事前学習のみ / SFT 後)の組み合わせ
実験2:事前学習モデルに、Few-shot だけで新しい課題(本文の冒頭 → 条番号)をさせる。
       例の数 k、例の選び方(シード)、ラベルを入れ替えた例、答えが文脈の中にある場合 で比べる
実験3:SFT モデルで、テンプレートの小さな違い(句読点・空白)で正解率がどう変わるか
重みは一切更新しない(プロンプトだけを変える)。

実行方法(review_nlp_dl で):
  .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson12_prompting.py --config dir_lesson_nlp_dl/configs/lesson12/prompting/1_formats.yaml
  (2_icl.yaml、3_template.yaml も。同時に回してよい)
  .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson12_prompting.py     # 引数なし:保存した結果から3つの表を出す
"""
from __future__ import annotations

import logging
import random
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import results_dir_of, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.data import build_data  # noqa: E402
from common.cfg.minigpt import MiniGPT, load_model  # noqa: E402
from common.cfg import decoding  # noqa: E402  第9回の部品(このファイルにも generate があるので、モジュールごと読む)
from common.cfg.legal_sft import PAD_ID, task_a, task_b, build_sft_data  # noqa: E402  第10回の部品
import lesson11_rlhf_dpo as r  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ==================== 設定 ====================
# 実験で変える値は YAML(configs/lesson12/prompting/)の prompt に書く。
CONFIG_DIR = CONFIGS_DIR / "lesson12/prompting"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ
HEAD_RE = re.compile(r"^第[一二三四五六七八九十百千]+条(の[一二三四五六七八九十]+)?$")  # 条番号の形(実験で変える値ではない)
MODELS = ["事前学習のみ", "SFT"]
GROUPS = ["SFT学習", "SFT未使用"]


# ==================== プロンプト ====================
def fmt_pretrain(head: str, shots: list, cfg) -> str:
    """事前学習データと同じ形:改行のあとに「第N条 」。shots は (条番号, 本文) の例。"""
    return "\n" + "".join(f"{h} {b}\n" for h, b in shots) + f"{head} "


def fmt_question(head: str, shots: list, cfg) -> str:
    """第10回の SFT テンプレートの形:「質問 第N条の条文は。回答 」。"""
    return "".join(task_a(h, b, cfg)[0] + b + cfg.sft.eos for h, b in shots) + task_a(head, "", cfg)[0]


def fmt_reverse(body: str, shots: list, cfg) -> str:
    """実験2の課題:「「本文の冒頭」は第N条」の形で、条番号を答えさせる。"""
    n = cfg.sft.hint_chars
    return "".join(f"「{b[:n]}」は{h}\n" for h, b in shots) + f"「{body[:n]}」は"


# ==================== 生成と採点 ====================
@torch.no_grad()
def generate(model: MiniGPT, prompt: str, stoi: dict, itos: list, max_chars: int, cfg) -> str:
    """greedy で生成し、改行で止める。"""
    eos = cfg.sft.eos
    ids = torch.tensor([[stoi.get(c, PAD_ID) for c in prompt]])
    n = min(max_chars, cfg.model.block_size - ids.size(1))
    out = decoding.generate(model, ids, dict(kind="greedy"), n, stoi[eos])[0]
    return "".join(itos[t] for t in out).split(eos)[0]


def prefix_ok(out: str, body: str, cfg) -> bool:
    """正解の本文の冒頭 match_chars 文字(短ければ全部)と一致するか。"""
    n = min(cfg.eval.match_chars, len(body))
    return out[:n] == body[:n]


def pick_shots(pool: list, k: int, exclude: str, rng: random.Random) -> list:
    """例を k 個選ぶ(質問と同じ条文は除く)。"""
    return rng.sample([a for a in pool if a[0] != exclude], k)


# ==================== 確認 ====================
def sanity_checks(data: dict, stoi: dict, short_pool: list, cfg) -> None:
    """プロンプトが文脈に収まるか、語彙にない文字がないか、例と質問が重ならないかを確かめる。"""
    gr = data["groups"]
    assert not {h for h, _ in gr["SFT学習"]} & {h for h, _ in gr["SFT未使用"]}
    P, bs = cfg.prompt, cfg.model.block_size
    rng = random.Random(cfg.seed)
    long1 = long2 = 0
    for name in GROUPS:
        for head, body in gr[name][:cfg.eval.n]:
            shot = pick_shots(short_pool, 1, head, rng)
            for f in [fmt_pretrain, fmt_question]:
                long1 = max(long1, len(f(head, shot, cfg)))
            for seed in P.shot_seeds:
                p = fmt_reverse(body, pick_shots(gr["SFT学習"], max(P.shot_ks), head, random.Random(seed)), cfg)
                long2 = max(long2, len(p))
    assert bs - long1 >= cfg.eval.match_chars and bs - long2 >= P.max_answer_chars
    print(f"[確認1] OK:いちばん長いプロンプト 実験1 {long1} 文字(残り {bs - long1}、{cfg.eval.match_chars} 以上必要)、"
          f"実験2 {long2} 文字(残り {bs - long2}、{P.max_answer_chars} 以上必要)")
    unk = {c for c in "質問回答の条文は。「」第\n " if c not in stoi}
    assert not unk
    print("[確認2] OK:プロンプトの決まった文字は、すべて語彙にある")
    print(f"[確認3] OK:SFT学習 と SFT未使用 の条文は重ならない。Few-shot の例は SFT学習 の条文から、質問と別の条文を選ぶ"
          f"(実験1 の例の候補:本文 {P.shot_max_chars} 文字以下の {len(short_pool)} 条)")
    head, body = gr["SFT未使用"][0]
    shot = pick_shots(short_pool, 1, head, random.Random(cfg.seed))
    print("[確認4] プロンプトの例(SFT未使用 の1問目。改行は ⏎ で表示):")
    for name, p in [("事前学習の形", fmt_pretrain(head, [], cfg)), ("質問の形", fmt_question(head, [], cfg)),
                    ("事前学習の形+1例", fmt_pretrain(head, shot, cfg)), ("質問の形+1例", fmt_question(head, shot, cfg)),
                    ("実験2 k=2", fmt_reverse(body, pick_shots(gr["SFT学習"], 2, head, random.Random(cfg.seed)), cfg))]:
        print(f"   {name:<12}: {p.replace(chr(10), '⏎')}")


# ==================== 実験 ====================
def exp1_formats(models: dict, data: dict, stoi: dict, itos: list, short_pool: list, cfg) -> dict:
    """実験1:4つの形式 × 2つのモデル × 2つのグループで、条文の冒頭が合う割合を測る。
    結果は JSON に保存するので、(モデル, 形式, グループ) の組を [モデル, 形式, グループ, 値] の行にする。"""
    P = cfg.prompt
    formats = {"事前学習の形": (fmt_pretrain, 0), "質問の形": (fmt_question, 0),
               "事前学習の形+1例": (fmt_pretrain, 1), "質問の形+1例": (fmt_question, 1)}
    rate, shown = [], []
    for mname, model in models.items():
        for fname, (f, k) in formats.items():
            for gname in GROUPS:
                rng = random.Random(cfg.seed)
                hits, ex = 0, []
                for head, body in data["groups"][gname][:cfg.eval.n]:
                    p = f(head, pick_shots(short_pool, k, head, rng), cfg)
                    out = generate(model, p, stoi, itos, cfg.model.block_size, cfg)
                    hits += prefix_ok(out, body, cfg)
                    ex.append((head, out, body))
                rate.append([mname, fname, gname, hits / cfg.eval.n])
                shown.append([mname, fname, gname, ex[:P.num_show]])
        log.info("実験1:%s 終了", mname)
    return {"rate": rate, "examples": shown, "formats": list(formats)}


def exp2_icl(base: MiniGPT, sft: MiniGPT, data: dict, stoi: dict, itos: list, cfg) -> dict:
    """実験2:事前学習モデルに Few-shot で「本文の冒頭 → 条番号」をさせる。"""
    P = cfg.prompt
    pool, qs = data["groups"]["SFT学習"], data["groups"]["SFT未使用"][:cfg.eval.n]
    kmax = max(P.shot_ks)
    rows = []

    def run(model, k: int, seed: int, shuffle: bool, answer_in_context: bool = False) -> tuple[float, float, float, list]:
        rng = random.Random(seed)
        form = hit = sub = 0
        outs = []
        for head, body in qs:
            shots = pick_shots(pool, k, head, rng)
            if answer_in_context:                     # 例の1つを、質問と同じ条文にする(答えが文脈の中にある)
                shots[rng.randrange(k)] = (head, body)
            if shuffle and k > 1:                      # 例の条番号だけを入れ替える(本文と条番号の対応を壊す)
                heads = [h for h, _ in shots]
                heads = heads[1:] + heads[:1]
                shots = [(h, b) for h, (_, b) in zip(heads, shots)]
            out = generate(model, fmt_reverse(body, shots, cfg), stoi, itos, P.max_answer_chars, cfg)
            form += bool(HEAD_RE.match(out))
            hit += out == head
            sub += head in out                        # ゆるい基準:正解の条番号が出力のどこかにある
            outs.append((head, out))
        return form / len(qs), hit / len(qs), sub / len(qs), outs[:P.num_show]

    for k in P.shot_ks:
        for seed in (P.shot_seeds if k > 0 else P.shot_seeds[:1]):
            rows.append(("事前学習のみ", f"k={k}", seed, *run(base, k, seed, False)))
    for seed in P.shot_seeds:
        rows.append(("事前学習のみ", f"k={kmax} 条番号を入れ替え", seed, *run(base, kmax, seed, True)))
    for seed in P.shot_seeds:
        rows.append(("事前学習のみ", f"k={kmax} 答えが文脈にある", seed, *run(base, kmax, seed, False, True)))
    # 参考:SFT モデルに、学習したテンプレート(課題B)で同じ質問をする
    form = hit = sub = 0
    for head, body in qs:
        out = generate(sft, task_b(head, body, cfg)[0], stoi, itos, P.max_answer_chars, cfg)
        form += bool(HEAD_RE.match(out))
        hit += out == head
        sub += head in out
    rows.append(("SFT", "課題B のテンプレート", "-", form / len(qs), hit / len(qs), sub / len(qs), []))
    log.info("実験2 終了")
    return {"rows": rows}


def exp3_template(sft: MiniGPT, data: dict, stoi: dict, itos: list, cfg) -> list:
    """実験3:SFT のテンプレートを少しだけ変えて、条文の冒頭が合う割合を測る。"""
    variants = {
        "学習と同じ「質問 …の条文は。回答 」": lambda h: f"質問 {h}の条文は。回答 ",
        "句点を読点に「…の条文は、回答 」": lambda h: f"質問 {h}の条文は、回答 ",
        "句点を取る「…の条文は回答 」": lambda h: f"質問 {h}の条文は回答 ",
        "「質問」の後の空白を取る": lambda h: f"質問{h}の条文は。回答 ",
        "言い換え「…の本文は。回答 」": lambda h: f"質問 {h}の本文は。回答 ",
        "言い換え「…を教えて。回答 」": lambda h: f"質問 {h}を教えて。回答 ",
    }
    n, bs = cfg.eval.n, cfg.model.block_size
    rows = []
    for name, f in variants.items():
        hits = sum(prefix_ok(generate(sft, f(h), stoi, itos, bs, cfg), b, cfg) for h, b in data["groups"]["SFT学習"][:n])
        rows.append((name, hits / n))
    log.info("実験3 終了")
    return rows


# ==================== 表示 ====================
def show_exp1(e1: dict, P: dict, E: dict) -> None:
    """実験1の表と出力例を表示する。P は prompt、E は eval の設定(保存した結果からも表示できるよう dict で受ける)。"""
    rate = {(m, f, g): v for m, f, g, v in e1["rate"]}
    examples = {(m, f, g): ex for m, f, g, ex in e1["examples"]}
    print(f"\n=== 実験1:条文の冒頭 {E['match_chars']} 文字が合う割合(各 {E['n']} 問)===")
    print(f"{'形式':<16}" + "".join(f"{m + '/' + gname:>22}" for m in MODELS for gname in GROUPS))
    for fname in e1["formats"]:
        cells = [rate[(m, fname, gname)] for m in MODELS for gname in GROUPS]
        print(f"{fname:<16}" + "".join(f"{v:>22.0%}" for v in cells))
    print(f"\n実験1の出力例(各組み合わせで SFT学習 の先頭 {P['num_show']} 問、{P['show_chars']} 文字まで):")
    for fname in e1["formats"]:
        for m in MODELS:
            for head, out, body in examples[(m, fname, "SFT学習")]:
                print(f"  [{m}/{fname}] {head}\n     出力: {out[:P['show_chars']]}\n     正解: {body[:P['show_chars']]}")


def show_exp2(e2: dict, P: dict, E: dict, hint_chars: int) -> None:
    """実験2の表と出力例を表示する。"""
    kmax = max(P["shot_ks"])
    print(f"\n=== 実験2:Few-shot で「本文の冒頭 {hint_chars} 文字 → 条番号」(SFT未使用 の {E['n']} 問)===")
    print(f"{'モデル':<10}{'例':<20}{'シード':>6}{'条番号の形':>12}{'正解':>8}{'含む':>8}")
    for m, k, seed, form, hit, sub, _ in e2["rows"]:
        print(f"{m:<10}{k:<20}{seed!s:>6}{form:>12.0%}{hit:>8.0%}{sub:>8.0%}")
    print(f"\n実験2の出力例(k=0 と k={kmax} のシード 0、先頭 {P['num_show']} 問):")
    for m, k, seed, _, _, _, outs in e2["rows"]:
        if seed == 0 and k in ("k=0", f"k={kmax}", f"k={kmax} 答えが文脈にある"):
            for head, out in outs:
                print(f"  [{k}] 正解 {head}  出力 {out!r}")


def show_exp3(e3: list, E: dict) -> None:
    """実験3の表を表示する。"""
    print(f"\n=== 実験3:SFT モデル、テンプレートの小さな違い(SFT学習 の {E['n']} 問、冒頭 {E['match_chars']} 文字)===")
    for name, v in e3:
        print(f"  {name:<28}{v:>6.0%}")


def show(res: dict) -> None:
    """保存した1つの結果(実験1・2・3のどれか)を表示する。"""
    P, E = res["prompt"], res["eval"]
    if res["experiment"] == "formats":
        show_exp1(res["result"], P, E)
    elif res["experiment"] == "icl":
        show_exp2(res["result"], P, E, res["hint_chars"])
    else:
        show_exp3(res["result"], E)


# ==================== 実行 ====================
def prepare(cfg) -> tuple:
    """2つのモデル(事前学習のみ・SFT)とデータを用意する。SFT モデルは第11回と同じもの。"""
    torch.manual_seed(cfg.seed)
    base, vocab, _ = load_model(cfg, path_of(cfg.paths.models_dir) / cfg.model_path)
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, _, _ = build_data(cfg)
    data = build_sft_data(cfg, LOG_FLAG=False)
    sft = r.get_sft_model(base, data, stoi, pre_train, cfg)
    short_pool = [a for a in data["groups"]["SFT学習"] if len(a[1]) <= cfg.prompt.shot_max_chars]
    return base, vocab, stoi, data, sft, short_pool


def main() -> None:
    """--config があれば1つの実験をして保存し、なければ保存した結果から3つの表を出す。"""
    if "--config" not in sys.argv:
        order = ["formats", "icl", "template"]
        rs = sorted(load_results(results_dir_of(CONFIG_DIR)).values(), key=lambda x: order.index(x["experiment"]))
        for res in rs:
            show(res)
        return
    cfg, run_dir = setup()
    base, vocab, stoi, data, sft, short_pool = prepare(cfg)
    sanity_checks(data, stoi, short_pool, cfg)
    t0 = time.time()
    if cfg.experiment == "formats":
        result = exp1_formats({"事前学習のみ": base, "SFT": sft}, data, stoi, vocab, short_pool, cfg)
    elif cfg.experiment == "icl":
        result = exp2_icl(base, sft, data, stoi, vocab, cfg)
    elif cfg.experiment == "template":
        result = exp3_template(sft, data, stoi, vocab, cfg)
    else:
        raise ValueError(f"experiment は formats / icl / template のどれかです: {cfg.experiment}")
    log.info("実験の時間 %.0f秒", time.time() - t0)
    out = {"experiment": cfg.experiment, "prompt": cfg.prompt.to_dict(), "eval": {"n": cfg.eval.n, "match_chars": cfg.eval.match_chars}, "hint_chars": cfg.sft.hint_chars,
           "result": result}
    save_result(run_dir, out)
    show(out)


if __name__ == "__main__":
    main()
