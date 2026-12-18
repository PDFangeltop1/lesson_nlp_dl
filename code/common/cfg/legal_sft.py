"""法令の SFT(指示チューニング)データを作る部品(cfg 版)。

入っている部品(すべて 初出:第10回 lesson10_sft.py):
  関数   num_to_kanji、task_a、task_b、task_c、build_sft_data、encode_example、make_batches
  定数   IGNORE、PAD_ID、KANJI_DIGITS(実験で変える値ではないので、コードに残す)
         IGNORE は F.cross_entropy の既定値、PAD_ID は build_data の語彙の 0 番(<unk>)、KANJI_DIGITS は漢数字の表

使う項目:
  cfg.sft.seed, q_prefix, a_prefix, eos, max_body_chars, hint_chars, heldout_rate,
          fake_min, fake_max, num_fake_train, num_fake_eval, refusal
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
