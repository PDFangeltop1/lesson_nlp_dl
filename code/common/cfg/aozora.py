"""青空文庫のテキストを読み、トークンの片に切る(補講10b の混合と、忘れ方の評価で使う)。
2026-12-24 に open_lm.py から分けた(中身は変えていない)。

使う項目:cfg.paths.aozora_dir
"""
from __future__ import annotations

import re
from pathlib import Path

from common.paths import path_of


def clean_aozora(path: Path) -> str:
    """青空文庫のテキストから、ヘッダー・注記・ルビ・底本の情報を取り除く。"""
    t = path.read_bytes().decode("shift_jis", errors="replace")
    parts = re.split(r"-{20,}", t)
    body = parts[2] if len(parts) >= 3 else t              # 2本目の区切り線の後ろが本文
    body = body.split("底本：")[0]
    body = re.sub(r"《[^》]*》", "", body)                 # ルビ
    body = re.sub(r"［＃[^］]*］", "", body)               # 入力者の注記
    body = body.replace("｜", "")
    return re.sub(r"\n\s*\n+", "\n", body).strip()


def aozora_chunks(tok, names: list[str], size: int, cfg) -> list[list[int]]:
    """作品をトークンにして、size トークンずつの片に切る。"""
    out = []
    for n in names:
        ids = tok(clean_aozora(path_of(cfg.paths.aozora_dir) / f"{n}.txt"), add_special_tokens=False)["input_ids"]   # BOS をつけない(adds_bos のトークナイザで、最初の片だけ形が変わるため)
        out += [ids[i:i + size] for i in range(0, len(ids) - size + 1, size)]
    return out
