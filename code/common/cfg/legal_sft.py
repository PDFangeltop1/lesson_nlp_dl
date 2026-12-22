"""法令の SFT(指示チューニング)データを作る部品(cfg 版)。

入っている部品(すべて 初出:第10回 lesson10_sft.py):
  関数   num_to_kanji、task_a、task_b、task_c、build_sft_data、encode_example、make_batches
         all_heads、task_d、pick_others、fake_heads、unseen_real_branches、build_train_abcd、build_eval_abcd、
         build_sft_data_abcd(初出:補講10b lesson10b_open_lm_sft.py。2026-12-21 に 4 つの部品に分けた)
         task_kind、check_counts、check_no_leak、show_examples(課題A〜D のデータの確認。初出:補講10b の sanity_checks。2026-12-21 に分けた)
  定数   IGNORE、PAD_ID、KANJI_DIGITS(実験で変える値ではないので、コードに残す)
         IGNORE は F.cross_entropy の既定値、PAD_ID は build_data の語彙の 0 番(<unk>)、KANJI_DIGITS は漢数字の表

使う項目:
  cfg.sft.seed, q_prefix, a_prefix, eos, max_body_chars, hint_chars, heldout_rate,
          fake_min, fake_max, num_fake_train, num_fake_eval, refusal
  (課題D・課題A〜D のデータ)cfg.sft.refusal_d, cfg.data.num_fake_thousand_train, num_fake_branch_train,
          num_fake_eval, branch_suffixes, d_neg_rate, cfg.eval.n, cfg.seed
  cfg.data.val_every, cfg.model.block_size
"""
from __future__ import annotations

import random
from pathlib import Path

import torch

from common.paths import path_of

IGNORE = -100                   # 損失を計算しない位置の正解ラベル(F.cross_entropy の既定値)
PAD_ID = 0                      # 詰め物(<unk>)。損失は計算しない
KANJI_DIGITS = "〇一二三四五六七八九"


def num_to_kanji(n: int) -> str:
    """1〜9999 の整数を、条番号の漢数字にする(例:541 → 五百四十一、1050 → 千五十)。
    初出:第10回 lesson10_sft.py"""
    out = ""
    for value, unit in [(1000, "千"), (100, "百"), (10, "十")]:
        q, n = divmod(n, value)
        if q:
            out += ("" if q == 1 else KANJI_DIGITS[q]) + unit
    return out + (KANJI_DIGITS[n] if n else "")


def task_a(head: str, body: str, cfg) -> tuple[str, str]:
    """課題A:条番号から本文を答える。
    初出:第10回 lesson10_sft.py"""
    s = cfg.sft
    return f"{s.q_prefix}{head}の条文は。{s.a_prefix}", body + s.eos


def task_b(head: str, body: str, cfg) -> tuple[str, str]:
    """課題B:本文の冒頭から条番号を答える。
    初出:第10回 lesson10_sft.py"""
    s = cfg.sft
    return f"{s.q_prefix}「{body[:s.hint_chars]}」で始まる条文は何条か。{s.a_prefix}", head + s.eos


def task_c(fake_head: str, cfg) -> tuple[str, str]:
    """課題C:存在しない条番号には、拒否の文で答える。
    初出:第10回 lesson10_sft.py"""
    s = cfg.sft
    return f"{s.q_prefix}{fake_head}の条文は。{s.a_prefix}", s.refusal + s.eos


def law_txt(cfg) -> Path:
    """民法のテキストの場所(YAML の paths.law_txt)。"""
    return path_of(cfg.paths.law_txt)


def build_sft_data(cfg, LOG_FLAG: bool) -> dict:
    """条文を3つに分け、指示データ(学習用)と評価用の質問を作る。
    初出:第10回 lesson10_sft.py
    - SFT学習:事前学習で見た条文のうち (1 - heldout_rate)。SFT の学習に使う
    - SFT未使用:事前学習で見たが、SFT では使わない条文(heldout_rate)
    - 未学習:事前学習の検証用の条文。モデルは一度も見ていない"""
    s, every = cfg.sft, cfg.data.val_every
    rng = random.Random(s.seed)
    lines = law_txt(cfg).read_text(encoding="utf-8").splitlines()
    arts = {"事前学習で見た": [], "未学習": []}
    for i, l in enumerate(lines):
        head, body = l.split(" ", 1)
        #最大1回だけ分割するため、要素数は最大 1 + 1 = 2 個になります。2つ目以降のスペースは分割されず、後ろの要素に残ります。
        
        if len(body) <= s.max_body_chars:
            arts["未学習" if i % every == every - 1 else "事前学習で見た"].append((head, body))


    #長さがMAX_BODY_CHARSより短い条文が事前学習で見た数は525、未学習は42件
    if(LOG_FLAG):
        for k, v in arts.items():
            print("arts[{}] data length: {}".format(k, len(v)))

            
    seen = arts["事前学習で見た"][:]
    rng.shuffle(seen)
    n_hold = int(len(seen) * s.heldout_rate)
    groups = {"SFT学習": seen[n_hold:], "SFT未使用": seen[:n_hold], "未学習": arts["未学習"]}

    fakes = [f"第{num_to_kanji(n)}条" for n in rng.sample(range(s.fake_min, s.fake_max + 1), s.num_fake_train + s.num_fake_eval)]
    train = [task_a(h, b, cfg) for h, b in groups["SFT学習"]] + [task_b(h, b, cfg) for h, b in groups["SFT学習"]]
    train += [task_c(f, cfg) for f in fakes[:s.num_fake_train]]
    rng.shuffle(train)
    return {"train": train, "groups": groups, "fake_eval": fakes[s.num_fake_train:]}


def encode_example(prompt: str, answer: str, stoi: dict, mask_prompt: bool, cfg) -> tuple[torch.Tensor, torch.Tensor]:
    """1つの例を、入力と正解の ID 列(長さ block_size)にする。
    初出:第10回 lesson10_sft.py
    mask_prompt=True なら、プロンプトの位置の正解を IGNORE にして、回答の文字だけで損失を計算する。"""
    T = cfg.model.block_size
    ids = [stoi.get(c, PAD_ID) for c in prompt + answer]
    assert len(ids) <= T + 1, f"長すぎる例: {len(ids)} 文字"
    x, y = ids[:-1], ids[1:]                           # 1文字ずらして「次の文字」を正解にする
    if mask_prompt:
        n_prompt = len(prompt)
        y = [IGNORE] * (n_prompt - 1) + y[n_prompt - 1:]   # y[k] は ids[k+1]。回答の1文字目は y[n_prompt-1]
    pad = T - len(x)
    return torch.tensor(x + [PAD_ID] * pad), torch.tensor(y + [IGNORE] * pad)


def make_batches(train: list, stoi: dict, mask_prompt: bool, cfg) -> tuple[torch.Tensor, torch.Tensor]:
    """すべての学習例をテンソルにまとめる。
    初出:第10回 lesson10_sft.py"""
    pairs = [encode_example(p, a, stoi, mask_prompt, cfg) for p, a in train]
    return torch.stack([x for x, _ in pairs]), torch.stack([y for _, y in pairs])



# ==================== 課題D と、課題A〜D のデータ(初出:補講10b lesson10b_open_lm_sft.py)====================
def all_heads(cfg) -> set[str]:
    """民法に実在するすべての条番号。"""
    return {l.split(" ", 1)[0] for l in law_txt(cfg).read_text(encoding="utf-8").splitlines()}


def task_d(target: tuple[str, str] | None, others: list[tuple[str, str]], hint_from: tuple[str, str],
           rng: random.Random, cfg) -> tuple[str, str]:
    """課題D:条文を文脈に並べて、課題B と同じ質問をする。target が None なら答えは文脈にない。"""
    ctx = others + ([target] if target else [])
    rng.shuffle(ctx)
    hint = hint_from[1][:cfg.sft.hint_chars]
    prompt = "条文 " + "".join(f"{h} {b}\n" for h, b in ctx) + f"{cfg.sft.q_prefix}「{hint}」で始まる条文は何条か。{cfg.sft.a_prefix}"
    return prompt, (target[0] if target else cfg.sft.refusal_d) + cfg.sft.eos


def pick_others(pool: list, exclude: tuple, hint: str, k: int, rng: random.Random) -> list:
    """課題D の文脈に入れる、ほかの条文を k 個選ぶ(冒頭が質問のヒントと同じものは避ける)。"""
    cand = [a for a in pool if a != exclude and not a[1].startswith(hint)]
    return rng.sample(cand, k)


def fake_heads(real: set[str], rng: random.Random, cfg) -> tuple[list[str], list[str]]:
    """課題C:存在しない条番号を作る。第千番台と、架空の枝番号(実在の条に、ない「の◯」をつけたもの)。
    どちらも、先頭の num_fake_*_train 個を学習に、残りの num_fake_eval 個を評価に使う。"""
    thousands = [f"第{num_to_kanji(n)}条" for n in rng.sample(range(cfg.sft.fake_min, cfg.sft.fake_max + 1),
                                                                 cfg.data.num_fake_thousand_train + cfg.data.num_fake_eval)]
    plain = sorted(h for h in real if "の" not in h)
    branches = set()
    while len(branches) < cfg.data.num_fake_branch_train + cfg.data.num_fake_eval:
        h = f"{rng.choice(plain)}の{rng.choice(cfg.data.branch_suffixes)}"
        if h not in real:
            branches.add(h)
    branches = sorted(branches)
    rng.shuffle(branches)
    return thousands, branches


def unseen_real_branches(real: set[str], train_g: list, rng: random.Random, cfg) -> list[str]:
    """実在の枝番号で、SFT で答えを学習していないものを cfg.eval.n 個選ぶ(拒否してはいけない問題に使う)。"""
    trained_heads = {h for h, _ in train_g}
    cand = sorted(h for h in real if "の" in h and h not in trained_heads)
    return rng.sample(cand, cfg.eval.n)


def build_train_abcd(train_g: list, fake_train: list[str], rng: random.Random, cfg) -> list[tuple[str, str]]:
    """課題A〜D の学習データを作って混ぜる。fake_train は課題C に使う、学習用の架空の条番号。"""
    hint = cfg.sft.hint_chars
    train = [task_a(h, b, cfg) for h, b in train_g] + [task_b(h, b, cfg) for h, b in train_g]
    train += [task_c(f, cfg) for f in fake_train]
    for a in train_g:                                      # 課題D:答えが文脈にある(条文1つ+ほかの条文1つ)
        train.append(task_d(a, pick_others(train_g, a, a[1][:hint], 1, rng), a, rng, cfg))
    for a in rng.sample(train_g, int(len(train_g) * cfg.data.d_neg_rate)):  # 課題D:答えが文脈にない(ほかの条文2つ)
        train.append(task_d(None, pick_others(train_g, a, a[1][:hint], 2, rng), a, rng, cfg))
    rng.shuffle(train)
    return train


def build_eval_abcd(groups: dict, thousands_eval: list[str], branches_eval: list[str], real_branch: list[str],
                    rng: random.Random, cfg) -> dict:
    """評価の問題を作る。キーは「課題/グループ」、値は (プロンプト, (採点の種類, 条番号, 本文)) のリスト。"""
    hint = cfg.sft.hint_chars
    ev = {}
    for gname in ["SFT学習", "SFT未使用", "未学習"]:
        qs = groups[gname][:cfg.eval.n]
        ev[f"A/{gname}"] = [(task_a(h, b, cfg)[0], ("A", h, b)) for h, b in qs]
        ev[f"B/{gname}"] = [(task_b(h, b, cfg)[0], ("B", h, b)) for h, b in qs]
        pool = groups[gname]
        ev[f"D有/{gname}"] = [(task_d(a, pick_others(pool, a, a[1][:hint], 1, rng), a, rng, cfg)[0], ("D有", a[0], a[1]))
                             for a in qs]
    pool = groups["SFT未使用"]
    ev["D無/SFT未使用"] = [(task_d(None, pick_others(pool, a, a[1][:hint], 2, rng), a, rng, cfg)[0], ("D無", a[0], a[1]))
                         for a in pool[:cfg.eval.n]]
    ev["C/架空 第千番台"] = [(task_c(f, cfg)[0], ("C", f, "")) for f in thousands_eval]
    ev["C/架空 枝番号"] = [(task_c(f, cfg)[0], ("C", f, "")) for f in branches_eval]
    ev["A/実在の枝番号(SFT未使用)"] = [(task_c(h, cfg)[0], ("A枝", h, "")) for h in real_branch]
    return ev


def build_sft_data_abcd(cfg) -> dict:
    """第10回と同じグループ分けで、課題A〜D の学習データと評価の問題を作る。
    1つの乱数 rng を、架空の条番号 → 実在の枝番号 → 学習データ → 評価の問題 の順に使う。
    この順番を変えたり、部品ごとに別の乱数を作ったりすると、データが変わって学習済みのモデル・結果と合わなくなる。"""
    rng = random.Random(cfg.seed)
    groups = build_sft_data(cfg, False)["groups"]          # SFT学習 / SFT未使用 / 未学習(第10回と同じ分け方)
    real = all_heads(cfg)
    train_g = groups["SFT学習"]
    n_th, n_br = cfg.data.num_fake_thousand_train, cfg.data.num_fake_branch_train
    thousands, branches = fake_heads(real, rng, cfg)
    real_branch = unseen_real_branches(real, train_g, rng, cfg)
    fake_train = thousands[:n_th] + branches[:n_br]
    train = build_train_abcd(train_g, fake_train, rng, cfg)
    ev = build_eval_abcd(groups, thousands[n_th:], branches[n_br:], real_branch, rng, cfg)
    return {"train": train, "groups": groups, "eval": ev, "real": real,
            "fake_train": fake_train, "real_branch": real_branch}


# ==================== 課題A〜D のデータの確認(どのモデルでも同じ。初出:補講10b の sanity_checks)====================
def task_kind(p: str, a: str, cfg) -> str:
    """学習の例(プロンプト p、回答 a)が、課題 A / B / C / D有 / D無 のどれかを返す。"""
    if p.startswith("条文 "):
        return "D無" if a.startswith("条文から") else "D有"
    if a == cfg.sft.refusal + cfg.sft.eos:
        return "C"
    return "B" if "何条か" in p else "A"


def check_counts(data: dict, cfg) -> None:
    """確認1:課題ごとの学習の例の数と、グループごとの条文の数を表示する。"""
    gr = data["groups"]
    n = {}
    for p, a in data["train"]:
        k = task_kind(p, a, cfg)[0]                 # D有・D無 は D にまとめて数える
        n[k] = n.get(k, 0) + 1
    print(f"[確認1] 学習データ {len(data['train'])} 例(課題A {n['A']}、B {n['B']}、C {n['C']}、D {n['D']})。"
          f"グループ:SFT学習 {len(gr['SFT学習'])} 条、SFT未使用 {len(gr['SFT未使用'])} 条、未学習 {len(gr['未学習'])} 条")


def check_no_leak(data: dict) -> None:
    """確認2:評価の条文・条番号が、学習データに答えとして入っていないことを確かめる。"""
    gr, real = data["groups"], data["real"]
    train_text = "".join(p + a for p, a in data["train"])
    for gname in ["SFT未使用", "未学習"]:
        leak = [h for h, b in gr[gname] if b in train_text]
        assert not leak, f"{gname} の本文が学習データにある: {leak[:3]}"
    assert not set(data["fake_train"]) & {i[1][1] for k in ["C/架空 第千番台", "C/架空 枝番号"] for i in data["eval"][k]}
    assert not any(f in real for f in data["fake_train"])
    assert not set(data["real_branch"]) & {h for h, _ in gr["SFT学習"]}
    print("[確認2] OK:SFT未使用・未学習 の本文は学習データにない。架空の条番号は実在せず、学習と評価で重ならない。"
          "実在の枝番号の評価には、SFT で学習した条文を使っていない")


def show_examples(data: dict, cfg) -> None:
    """確認6:課題ごとに、学習データの例を1つずつ表示する(改行は ⏎)。"""
    print("[確認6] 学習データの例(改行は ⏎ で表示):")
    seen = set()
    for p, a in data["train"]:
        k = task_kind(p, a, cfg)
        if k not in seen:
            seen.add(k)
            print(f"   {k:<3}: {(p + a).replace(chr(10), '⏎')}")
