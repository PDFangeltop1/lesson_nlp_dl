"""第9回 応用6:第九条の書き出しに対して、デコーディングの方法を変えても誤りが直らないこと、
条番号のキーワード検索と照合なら防げることを確かめる。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson9_q6_lookup_vs_decoding.py --config dir_lesson_nlp_dl/configs/lesson9_answers/q6/article9.yaml
結果は data/lesson9_answers_results/q6/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.paths import path_of  # noqa: E402
from common.results import save_result  # noqa: E402
from common.cfg.minigpt import load_model  # noqa: E402
from common.cfg.decoding import generate, beam_search, match_rate  # noqa: E402  第9回の部品



def lookup(lines: list[str], article: str) -> str | None:
    """条番号の完全一致で条文の本文を取り出す(キーワード検索)。"""
    for l in lines:
        head, _, body = l.partition(" ")
        if head == article:
            return body
    return None


def verify(generated: str, source: str, target_chars: int) -> float:
    """生成した文が、根拠の条文の本文と先頭から何割一致するか。"""
    return match_rate(generated, source, min(len(source), target_chars))


def check_phase(lines: list[str], cfg) -> None:
    """検索が条番号どおりに条文を返すこと、存在しない条番号では None を返すことを確かめる。"""
    ARTICLE, PROMPT_BODY = cfg.article, cfg.prompt_body
    body = lookup(lines, ARTICLE)
    assert body is not None and body.startswith(PROMPT_BODY), body
    assert lookup(lines, "第九千九百九十九条") is None
    assert re.fullmatch(r"第.+条", ARTICLE)
    print(f"[確認] OK:検索で {ARTICLE} の本文が取れる(「{body[:20]}…」)")


def visualize(model, stoi, itos, lines: list[str], cfg) -> dict:
    """方法ごとの生成を、検索した本物の条文と照合して表示する。"""
    ARTICLE, PROMPT_BODY, GEN_CHARS, SHOW_CHARS = cfg.article, cfg.prompt_body, cfg.gen_chars, cfg.show_chars
    verify_ = lambda g, s: verify(g, s, cfg.target_chars)
    dec = lambda ids: "".join(itos[i] for i in ids)
    body = lookup(lines, ARTICLE)
    truth = body[len(PROMPT_BODY):]
    pid = [stoi.get(c, 0) for c in f"{ARTICLE} {PROMPT_BODY}"]
    nl = stoi["\n"]
    outs = {}
    for w in cfg.beam_widths:
        outs[f"ビーム 幅{w}" + ("(=greedy)" if w == 1 else "")] = dec(
            beam_search(model, torch.tensor([pid]), GEN_CHARS, w, nl, False))
    for t in cfg.temperatures:
        torch.manual_seed(cfg.seed)
        outs[f"温度 {t}"] = dec(generate(model, torch.tensor([pid]), dict(kind="sample", temperature=t),
                                         GEN_CHARS, nl)[0])
    print(f"\n本物の {ARTICLE}: {PROMPT_BODY}{truth[:SHOW_CHARS]}")
    print(f"{'方法':<16}{'照合':>6}  判定        生成した続き")
    for name, text in outs.items():
        r = verify_(text, truth)
        verdict = "OK        " if r >= cfg.verify_threshold else "根拠と不一致"
        print(f"{name:<16}{r:>6.0%}  {verdict}  {text[:SHOW_CHARS]}")
    print(f"{'検索(条番号)':<16}{verify_(truth, truth):>6.0%}  OK          {truth[:SHOW_CHARS]}")
    return {name: {"match": verify_(text, truth), "text": text} for name, text in outs.items()}


def main() -> None:
    """YAML の条番号で検索を確かめ、方法ごとの生成を照合して保存する"""
    cfg, run_dir = setup()
    model, vocab, _ = load_model(cfg, path_of(cfg.paths.models_dir) / cfg.model_path)
    model.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    lines = path_of(cfg.paths.law_txt).read_text(encoding="utf-8").splitlines()
    check_phase(lines, cfg)
    with torch.no_grad():
        save_result(run_dir, visualize(model, stoi, vocab, lines, cfg))


if __name__ == "__main__":
    main()
