"""第12回:プロンプトの書き方で、同じモデルの出力がどう変わるかを、ミニGPTで確かめる。

実験1:プロンプトの形式(事前学習の形 / 質問の形 / Few-shot)と、モデル(事前学習のみ / SFT 後)の組み合わせ
実験2:事前学習モデルに、Few-shot だけで新しい課題(本文の冒頭 → 条番号)をさせる。
       例の数 k、例の選び方(シード)、ラベルを入れ替えた例、答えが文脈の中にある場合 で比べる
実験3:SFT モデルで、テンプレートの小さな違い(句読点・空白)で正解率がどう変わるか
重みは一切更新しない(プロンプトだけを変える)。
"""
from __future__ import annotations

import logging
import random
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lesson7_mini_gpt as g  # noqa: E402
import lesson10_sft as s  # noqa: E402
import lesson11_rlhf_dpo as r  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ==================== 設定 ====================
SEED = 0                        # 乱数のシード
EVAL_N = 30                     # 各グループで評価する質問の数
MATCH_CHARS = 30                # 実験1・3:正解の冒頭この文字数が一致したら「正解」とする
SHOT_MAX_CHARS = 40             # 実験1:Few-shot の例に使う条文の本文の最大文字数(文脈 128 文字に収めるため)
HINT_CHARS = s.HINT_CHARS       # 実験2:質問に入れる本文の冒頭の文字数(第10回の課題B と同じ 15)
SHOT_KS = [0, 1, 2, 3]          # 実験2:Few-shot の例の数
SHOT_SEEDS = [0, 1, 2]          # 実験2:例の選び方を変えるシード
MAX_ANSWER_CHARS = 12           # 実験2:条番号の回答の最大文字数
HEAD_RE = re.compile(r"^第[一二三四五六七八九十百千]+条(の[一二三四五六七八九十]+)?$")  # 条番号の形
NUM_SHOW = 2                    # 表示する例の数
SHOW_CHARS = 40                 # 例を表示する文字数


# ==================== プロンプト ====================
def fmt_pretrain(head: str, shots: list) -> str:
    """事前学習データと同じ形:改行のあとに「第N条 」。shots は (条番号, 本文) の例。"""
    return "\n" + "".join(f"{h} {b}\n" for h, b in shots) + f"{head} "


def fmt_question(head: str, shots: list) -> str:
    """第10回の SFT テンプレートの形:「質問 第N条の条文は。回答 」。"""
    return "".join(s.task_a(h, b)[0] + b + s.EOS for h, b in shots) + s.task_a(head, "")[0]


def fmt_reverse(body: str, shots: list) -> str:
    """実験2の課題:「「本文の冒頭」は第N条」の形で、条番号を答えさせる。"""
    return "".join(f"「{b[:HINT_CHARS]}」は{h}\n" for h, b in shots) + f"「{body[:HINT_CHARS]}」は"


# ==================== 生成と採点 ====================
@torch.no_grad()
def generate(model: g.MiniGPT, prompt: str, stoi: dict, itos: list, max_chars: int) -> str:
    """greedy で生成し、改行で止める。"""
    ids = torch.tensor([[stoi.get(c, s.PAD_ID) for c in prompt]])
    n = min(max_chars, g.BLOCK_SIZE - ids.size(1))
    out = s.d.generate(model, ids, dict(kind="greedy"), n, stoi[s.EOS])[0]
    return "".join(itos[t] for t in out).split(s.EOS)[0]


def prefix_ok(out: str, body: str) -> bool:
    """正解の本文の冒頭 MATCH_CHARS 文字(短ければ全部)と一致するか。"""
    n = min(MATCH_CHARS, len(body))
    return out[:n] == body[:n]


def pick_shots(pool: list, k: int, exclude: str, rng: random.Random) -> list:
    """例を k 個選ぶ(質問と同じ条文は除く)。"""
    return rng.sample([a for a in pool if a[0] != exclude], k)


# ==================== 確認 ====================
def sanity_checks(data: dict, stoi: dict, short_pool: list) -> None:
    """プロンプトが文脈に収まるか、語彙にない文字がないか、例と質問が重ならないかを確かめる。"""
    gr = data["groups"]
    assert not {h for h, _ in gr["SFT学習"]} & {h for h, _ in gr["SFT未使用"]}
    rng = random.Random(SEED)
    long1 = long2 = 0
    for name in ["SFT学習", "SFT未使用"]:
        for head, body in gr[name][:EVAL_N]:
            shot = pick_shots(short_pool, 1, head, rng)
            for f in [fmt_pretrain, fmt_question]:
                long1 = max(long1, len(f(head, shot)))
            for seed in SHOT_SEEDS:
                p = fmt_reverse(body, pick_shots(gr["SFT学習"], max(SHOT_KS), head, random.Random(seed)))
                long2 = max(long2, len(p))
    assert g.BLOCK_SIZE - long1 >= MATCH_CHARS and g.BLOCK_SIZE - long2 >= MAX_ANSWER_CHARS
    print(f"[確認1] OK:いちばん長いプロンプト 実験1 {long1} 文字(残り {g.BLOCK_SIZE - long1}、{MATCH_CHARS} 以上必要)、"
          f"実験2 {long2} 文字(残り {g.BLOCK_SIZE - long2}、{MAX_ANSWER_CHARS} 以上必要)")
    unk = {c for c in "質問回答の条文は。「」第\n " if c not in stoi}
    assert not unk
    print("[確認2] OK:プロンプトの決まった文字は、すべて語彙にある")
    print(f"[確認3] OK:SFT学習 と SFT未使用 の条文は重ならない。Few-shot の例は SFT学習 の条文から、質問と別の条文を選ぶ"
          f"(実験1 の例の候補:本文 {SHOT_MAX_CHARS} 文字以下の {len(short_pool)} 条)")
    head, body = gr["SFT未使用"][0]
    shot = pick_shots(short_pool, 1, head, random.Random(SEED))
    print("[確認4] プロンプトの例(SFT未使用 の1問目。改行は ⏎ で表示):")
    for name, p in [("事前学習の形", fmt_pretrain(head, [])), ("質問の形", fmt_question(head, [])),
                    ("事前学習の形+1例", fmt_pretrain(head, shot)), ("質問の形+1例", fmt_question(head, shot)),
                    ("実験2 k=2", fmt_reverse(body, pick_shots(gr["SFT学習"], 2, head, random.Random(SEED))))]:
        print(f"   {name:<12}: {p.replace(chr(10), '⏎')}")


# ==================== 実験 ====================
def exp1_formats(models: dict, data: dict, stoi: dict, itos: list, short_pool: list) -> dict:
    """実験1:4つの形式 × 2つのモデル × 2つのグループで、条文の冒頭が合う割合を測る。"""
    formats = {"事前学習の形": (fmt_pretrain, 0), "質問の形": (fmt_question, 0),
               "事前学習の形+1例": (fmt_pretrain, 1), "質問の形+1例": (fmt_question, 1)}
    res, shown = {}, {}
    for mname, model in models.items():
        for fname, (f, k) in formats.items():
            for gname in ["SFT学習", "SFT未使用"]:
                rng = random.Random(SEED)
                hits, ex = 0, []
                for head, body in data["groups"][gname][:EVAL_N]:
                    p = f(head, pick_shots(short_pool, k, head, rng))
                    out = generate(model, p, stoi, itos, g.BLOCK_SIZE)
                    hits += prefix_ok(out, body)
                    ex.append((head, out, body))
                res[(mname, fname, gname)] = hits / EVAL_N
                shown[(mname, fname, gname)] = ex[:NUM_SHOW]
        log.info("実験1:%s 終了", mname)
    return {"rate": res, "examples": shown, "formats": list(formats)}


def exp2_icl(base: g.MiniGPT, sft: g.MiniGPT, data: dict, stoi: dict, itos: list) -> dict:
    """実験2:事前学習モデルに Few-shot で「本文の冒頭 → 条番号」をさせる。"""
    pool, qs = data["groups"]["SFT学習"], data["groups"]["SFT未使用"][:EVAL_N]
    rows = []

    def run(model, k: int, seed: int, shuffle: bool, answer_in_context: bool = False) -> tuple[float, float, list]:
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
            out = generate(model, fmt_reverse(body, shots), stoi, itos, MAX_ANSWER_CHARS)
            form += bool(HEAD_RE.match(out))
            hit += out == head
            sub += head in out                        # ゆるい基準:正解の条番号が出力のどこかにある
            outs.append((head, out))
        return form / len(qs), hit / len(qs), sub / len(qs), outs[:NUM_SHOW]

    for k in SHOT_KS:
        for seed in (SHOT_SEEDS if k > 0 else SHOT_SEEDS[:1]):
            rows.append(("事前学習のみ", f"k={k}", seed, *run(base, k, seed, False)))
    for seed in SHOT_SEEDS:
        rows.append(("事前学習のみ", f"k={max(SHOT_KS)} 条番号を入れ替え", seed, *run(base, max(SHOT_KS), seed, True)))
    for seed in SHOT_SEEDS:
        rows.append(("事前学習のみ", f"k={max(SHOT_KS)} 答えが文脈にある", seed, *run(base, max(SHOT_KS), seed, False, True)))
    # 参考:SFT モデルに、学習したテンプレート(課題B)で同じ質問をする
    form = hit = sub = 0
    for head, body in qs:
        out = generate(sft, s.task_b(head, body)[0], stoi, itos, MAX_ANSWER_CHARS)
        form += bool(HEAD_RE.match(out))
        hit += out == head
        sub += head in out
    rows.append(("SFT", "課題B のテンプレート", "-", form / len(qs), hit / len(qs), sub / len(qs), []))
    log.info("実験2 終了")
    return {"rows": rows}


def exp3_template(sft: g.MiniGPT, data: dict, stoi: dict, itos: list) -> list:
    """実験3:SFT のテンプレートを少しだけ変えて、条文の冒頭が合う割合を測る。"""
    variants = {
        "学習と同じ「質問 …の条文は。回答 」": lambda h: f"質問 {h}の条文は。回答 ",
        "句点を読点に「…の条文は、回答 」": lambda h: f"質問 {h}の条文は、回答 ",
        "句点を取る「…の条文は回答 」": lambda h: f"質問 {h}の条文は回答 ",
        "「質問」の後の空白を取る": lambda h: f"質問{h}の条文は。回答 ",
        "言い換え「…の本文は。回答 」": lambda h: f"質問 {h}の本文は。回答 ",
        "言い換え「…を教えて。回答 」": lambda h: f"質問 {h}を教えて。回答 ",
    }
    rows = []
    for name, f in variants.items():
        hits = sum(prefix_ok(generate(sft, f(h), stoi, itos, g.BLOCK_SIZE), b) for h, b in data["groups"]["SFT学習"][:EVAL_N])
        rows.append((name, hits / EVAL_N))
    log.info("実験3 終了")
    return rows


# ==================== 表示 ====================
def visualize(e1: dict, e2: dict, e3: list) -> None:
    """3つの実験の結果を表にして表示する。"""
    print(f"\n=== 実験1:条文の冒頭 {MATCH_CHARS} 文字が合う割合(各 {EVAL_N} 問)===")
    print(f"{'形式':<16}" + "".join(f"{m + '/' + gname:>22}" for m in ["事前学習のみ", "SFT"] for gname in ["SFT学習", "SFT未使用"]))
    for fname in e1["formats"]:
        cells = [e1["rate"][(m, fname, gname)] for m in ["事前学習のみ", "SFT"] for gname in ["SFT学習", "SFT未使用"]]
        print(f"{fname:<16}" + "".join(f"{v:>22.0%}" for v in cells))
    print(f"\n実験1の出力例(各組み合わせで SFT学習 の先頭 {NUM_SHOW} 問、{SHOW_CHARS} 文字まで):")
    for fname in e1["formats"]:
        for m in ["事前学習のみ", "SFT"]:
            for head, out, body in e1["examples"][(m, fname, "SFT学習")]:
                print(f"  [{m}/{fname}] {head}\n     出力: {out[:SHOW_CHARS]}\n     正解: {body[:SHOW_CHARS]}")
    print(f"\n=== 実験2:Few-shot で「本文の冒頭 {HINT_CHARS} 文字 → 条番号」(SFT未使用 の {EVAL_N} 問)===")
    print(f"{'モデル':<10}{'例':<20}{'シード':>6}{'条番号の形':>12}{'正解':>8}{'含む':>8}")
    for m, k, seed, form, hit, sub, _ in e2["rows"]:
        print(f"{m:<10}{k:<20}{seed!s:>6}{form:>12.0%}{hit:>8.0%}{sub:>8.0%}")
    print(f"\n実験2の出力例(k=0 と k={max(SHOT_KS)} のシード 0、先頭 {NUM_SHOW} 問):")
    for m, k, seed, _, _, _, outs in e2["rows"]:
        if seed == 0 and k in ("k=0", f"k={max(SHOT_KS)}", f"k={max(SHOT_KS)} 答えが文脈にある"):
            for head, out in outs:
                print(f"  [{k}] 正解 {head}  出力 {out!r}")
    print(f"\n=== 実験3:SFT モデル、テンプレートの小さな違い(SFT学習 の {EVAL_N} 問、冒頭 {MATCH_CHARS} 文字)===")
    for name, v in e3:
        print(f"  {name:<28}{v:>6.0%}")


def main() -> None:
    """2つのモデルを読み込み、3つの実験をする。"""
    torch.manual_seed(SEED)
    base, vocab, _ = g.load_model()
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, _, _ = g.build_data()
    data = s.build_sft_data(LOG_FLAG=False)
    sft = r.get_sft_model(base, data, stoi, pre_train)
    short_pool = [a for a in data["groups"]["SFT学習"] if len(a[1]) <= SHOT_MAX_CHARS]
    sanity_checks(data, stoi, short_pool)
    t0 = time.time()
    e1 = exp1_formats({"事前学習のみ": base, "SFT": sft}, data, stoi, vocab, short_pool)
    e2 = exp2_icl(base, sft, data, stoi, vocab)
    e3 = exp3_template(sft, data, stoi, vocab)
    log.info("実験の合計 %.0f秒", time.time() - t0)
    visualize(e1, e2, e3)


if __name__ == "__main__":
    main()
