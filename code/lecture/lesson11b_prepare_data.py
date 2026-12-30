"""補講11b:DPO の好みの組と、忘却を測るテキストを準備する(学習はしない)

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11b_prepare_data.py --config dir_lesson_nlp_dl/configs/lesson11b/prepare_data/llmjp.yaml

作るもの(YAML の paths の場所。Git には含めない):
    raw/<法令>.xml・.txt、raw/wikipedia.jsonl、raw/meta.json   取得したものと、取得日時・法令番号・記事の URL(保存済みなら取得しない)
    <out_dir>/pref.jsonl            好みの組。1 行に 1 組(task は A / D有 / D無、split は train / held)
    <out_dir>/forget_chunks.json    忘却の評価用の片(トークンの番号)

条文の分け方:train は「SFT学習」、held は「SFT未使用」と「未学習」(どちらも SFT で答えを学習していない)。
好みの組:
    A    chosen = 正しい本文、rejected = 本文が一番似ている別の条文の本文
    D有  文脈 5 条に答えがある。chosen = 正しい条番号、rejected = 文脈で答えのすぐ前かすぐ後にある条文の条番号
    D無  文脈 5 条に答えがない。chosen = 拒否の文、rejected = 文脈にある条番号
"""
from __future__ import annotations

import json
import logging
import random
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import ConfigError, load_config, parse_args  # noqa: E402
from common.paths import path_of  # noqa: E402
from common.cfg.aozora import aozora_chunks  # noqa: E402
from common.cfg.d_task import item, unique_hint  # noqa: E402
from common.cfg.legal_sft import build_sft_data_abcd, pick_others, task_a  # noqa: E402
from common.cfg.open_lm import load_tokenizer  # noqa: E402
from lecture.lesson7_prepare_data import article_text  # noqa: E402  第7回と同じ形の 1 行にする

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
KATAKANA_STYLE = re.compile(r"[ァ-ヶ]{1,}(?=[一-龠])[一-龠]+[ァ-ヶ]")   # 「之ヲ罰ス」のような、カタカナ書きの条文


# ==================== 好みの組 ====================
def ngrams(text: str, n: int) -> set[str]:
    """文字 n-gram の集合。"""
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def similar_article(target: tuple, pool: list, n: int, match_chars: int) -> tuple:
    """本文の文字 n-gram の一致(Jaccard 係数)が一番大きい別の条文を返す。冒頭 match_chars 文字が同じ条文は、採点で正解になるので除く。"""
    t = ngrams(target[1], n)
    cand = [a for a in pool if a[0] != target[0] and a[1][:match_chars] != target[1][:match_chars]]
    return max(cand, key=lambda a: len(t & ngrams(a[1], n)) / len(t | ngrams(a[1], n)))


def ctx_order(it: dict) -> list[str]:
    """文脈の条番号を、プロンプトに並んでいる順に返す。"""
    text = "\n" + it["prompt"].split(" ", 1)[1]                 # 先頭の「条文 」を取り、どの条文も「改行+条番号+空白」で始まる形にする
    return sorted(it["ctx"], key=lambda h: text.index(f"\n{h} "))


def item_at(pos: int, target: tuple, others: list, hint: str, rng: random.Random, src) -> dict:
    """答えが文脈の pos 番目に来る課題D有の問題を作る(文脈の並びは乱数なので、pos 番目に来るまで並べ直す)。"""
    while True:
        it = item(target, others, target, hint, rng, src)
        if it["answer_pos"] == pos:
            return it


def build_pairs(targets: list, pool: list, split: str, rng: random.Random, cfg, src) -> list[dict]:
    """1 つの split の好みの組を作る。targets は課題D に使う条文(ヒントで答えが 1 つに決まるもの)、pool は split の全部の条文。"""
    eos, out = src.sft.eos, []
    for a in pool:                                               # 課題A
        prompt, chosen = task_a(a[0], a[1], src)
        r = similar_article(a, pool, cfg.pref.sim_ngram, src.eval.match_chars)
        out.append({"task": "A", "split": split, "head": a[0], "prompt": prompt, "chosen": chosen, "rejected": r[1] + eos, "rejected_head": r[0]})
    return out + build_d_pairs(targets, pool, split, rng, cfg.pref.num_ctx, src)


def build_d_pairs(targets: list, pool: list, split: str, rng: random.Random, k: int, src) -> list[dict]:
    """課題D有・D無の好みの組を作る。文脈の条文 k 個は pool から選ぶ(長い条文の評価 lesson11b_long_articles.py でも使う)。"""
    eos, hc, out = src.sft.eos, src.sft.hint_chars, []
    order = targets[:]
    rng.shuffle(order)
    for i, a in enumerate(order):                                # 課題D有・D無:答え(rejected)の位置を 1〜k 番目に順に割り当てる
        pos, hint = i % k + 1, a[1][:hc]
        it = item_at(pos, a, pick_others(pool, a, hint, k - 1, rng), hint, rng, src)
        side = 1 if pos == 1 else -1 if pos == k else (1 if (i // k + pos) % 2 else -1)   # 端は片側だけ。中は前と後を交互に
        out.append({"task": "D有", "split": split, "head": a[0], "prompt": it["prompt"], "chosen": it["gold"] + eos,
                    "rejected": ctx_order(it)[pos - 1 + side] + eos, "answer_pos": pos, "side": side, "ctx": ctx_order(it)})
        it = item(None, pick_others(pool, a, hint, k, rng), a, hint, rng, src)
        out.append({"task": "D無", "split": split, "head": a[0], "prompt": it["prompt"], "chosen": src.sft.refusal_d + eos,
                    "rejected": ctx_order(it)[pos - 1] + eos, "rejected_pos": pos, "ctx": ctx_order(it)})
    return out


def build_all_pairs(cfg, src) -> list[dict]:
    """学習用(SFT学習)と評価用(SFT未使用+未学習)の好みの組を作る。"""
    g = build_sft_data_abcd(src)["groups"]
    every = g["SFT学習"] + g["SFT未使用"] + g["未学習"]
    rng, hc = random.Random(cfg.seed), src.sft.hint_chars
    out = []
    for split, pool in [("train", g["SFT学習"]), ("held", g["SFT未使用"] + g["未学習"])]:
        out += build_pairs(unique_hint(pool, every, hc), pool, split, rng, cfg, src)
    log.info("条文の数: %s", {k: len(v) for k, v in g.items()})
    return out


def check_pairs(pairs: list[dict], tok, cfg) -> None:
    """好みの組の確認:条文の重なり、chosen と rejected、位置と前後の偏り、長さ。"""
    by = {s: [p for p in pairs if p["split"] == s] for s in ["train", "held"]}
    used = {s: {p["head"] for p in ps} | {h for p in ps for h in p.get("ctx", [p.get("rejected_head")])} for s, ps in by.items()}
    assert not used["train"] & used["held"], "学習用と評価用の条文が重なっています(文脈・rejected の条文もふくむ)"
    assert all(p["chosen"] != p["rejected"] for p in pairs)
    for p in pairs:
        if p["task"] == "D有":
            assert p["ctx"][p["answer_pos"] - 1] == p["head"] == p["chosen"].strip() and p["rejected"].strip() in p["ctx"]
        if p["task"] == "D無":
            assert p["head"] not in p["ctx"] and p["rejected"].strip() in p["ctx"]
    print("[確認1] OK:学習用と評価用の条文の重なりなし(文脈・rejected もふくむ)。chosen と rejected が同じ組なし。D有は答えが文脈にあり、D無はない")
    for s, ps in by.items():
        d = [p for p in ps if p["task"] == "D有"]
        print(f"[確認2] {s}:組の数 {dict(Counter(p['task'] for p in ps))}、D有の答えの位置 {dict(sorted(Counter(p['answer_pos'] for p in d).items()))}、"
              f"rejected の前(-1)後(+1) {dict(sorted(Counter(p['side'] for p in d).items()))}")
    for t in ["A", "D有", "D無"]:
        n = [len(tok(p["prompt"] + p["chosen"])["input_ids"]) for p in pairs if p["task"] == t]
        print(f"[確認3] {t} の長さ(トークン、プロンプト+chosen):平均 {sum(n) / len(n):.0f}、最大 {max(n)}")
    for t in ["A", "D有", "D無"]:
        for p in [p for p in pairs if p["task"] == t and p["split"] == "train"][:cfg.show.n]:
            print(f"[例] {t}({p['head']})\n  prompt  : {p['prompt']}\n  chosen  : {p['chosen'].strip()}\n  rejected: {p['rejected'].strip()}")


# ==================== 忘却を測るテキスト ====================
def fetch_law(title: str, law_id: str, raw_dir: Path, cfg) -> tuple[list[str], dict]:
    """法令の XML を取得し(保存済みならそれを使う)、本則の条文の行とメタ情報を返す。"""
    path, url = raw_dir / f"{title}.xml", cfg.api.url_base + law_id
    if not path.exists():
        log.info("取得開始: %s %s", title, url)
        try:
            with urllib.request.urlopen(url, timeout=cfg.api.timeout_sec) as r:
                path.write_bytes(r.read())
        except Exception as e:
            log.error("取得に失敗しました: %s", e)
            raise
    root = ET.fromstring(path.read_bytes())
    law = root.find(".//Law")
    got = root.findtext(".//LawBody/LawTitle", default="")
    if got != title:
        raise ConfigError(f"法令ID {law_id} の題名が違います: {got}(YAML は {title})")
    lines = [article_text(a) for a in root.find(".//LawBody/MainProvision").iter("Article")]
    lines = [l for l in lines if l.split(" ", 1)[-1] != "削除"]
    text = "\n".join(lines) + "\n"
    (raw_dir / f"{title}.txt").write_text(text, encoding="utf-8")
    meta = {"law_id": law_id, "law_num": law.findtext("LawNum", default=""), "source": url,
            "fetched_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(), "num_articles": len(lines), "num_chars": len(text),
            "「民法」の数": text.count("民法"), "カタカナ書きの条文": sum(bool(KATAKANA_STYLE.search(l)) for l in lines)}
    return lines, meta


def fetch_wikipedia(raw_dir: Path, cfg) -> list[dict]:
    """日本語 Wikipedia の各ファイルの先頭から記事を選び、保存する(保存済みならそれを使う)。"""
    path, w = raw_dir / "wikipedia.jsonl", cfg.wikipedia
    if path.exists():
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    fs = HfFileSystem()
    rng, rows = random.Random(cfg.seed), []
    for i in range(w.num_files):
        f = f"{w.subset}/train-{i:05d}-of-{w.num_files:05d}.parquet"
        with fs.open(f"datasets/{w.dataset}@{w.revision}/{f}") as fp:                 # 先頭の記事だけを読む(全体はダウンロードしない)
            head = next(pq.ParquetFile(fp).iter_batches(batch_size=w.rows_per_file)).to_pylist()
        ok = [r for r in head if len(r["text"]) >= w.min_chars and not any(x in r["text"] for x in w.exclude_words)]
        rows += rng.sample(ok, w.articles_per_file)
        log.info("Wikipedia %s:条件に合う記事 %d 本から %d 本", f, len(ok), w.articles_per_file)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def split_chunks(tok, text: str, size: int) -> list[list[int]]:
    """文章をトークンにして、size トークンずつの片に切る(BOS はつけない。青空文庫と同じ)。"""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return [ids[i:i + size] for i in range(0, len(ids) - size + 1, size)]


def build_forget(tok, cfg, src) -> tuple[dict, dict]:
    """テキストの種類ごとに、同じ数・同じ長さの片を選ぶ。青空文庫は補講10c の忘却の評価とまったく同じ片にする。"""
    raw_dir, n, size = path_of(cfg.paths.raw_dir), cfg.forget.chunks, cfg.forget.chunk
    if (n, size) != (src.aozora.forget_chunks, src.aozora.forget_chunk):
        raise ConfigError("片の数・長さを、補講10c の忘却の評価と同じにしてください")
    raw_dir.mkdir(parents=True, exist_ok=True)
    chunks, meta = {}, {}
    for title, law_id in cfg.laws.to_dict().items():
        lines, meta[title] = fetch_law(title, law_id, raw_dir, cfg)
        cand = split_chunks(tok, "\n".join(lines), size)
        meta[title]["num_chunks"] = len(cand)
        chunks[title] = random.Random(cfg.seed).sample(cand, n)
    wiki, rng = fetch_wikipedia(raw_dir, cfg), random.Random(cfg.seed)
    cands = [c for c in (split_chunks(tok, r["text"], size) for r in wiki) if c]
    chunks["Wikipedia"] = [rng.choice(c) for c in rng.sample(cands, n)]        # 1 記事から 1 片
    w = cfg.wikipedia
    meta["Wikipedia"] = {"dataset": w.dataset, "subset": w.subset, "revision": w.revision, "license": "CC BY-SA 3.0 / GFDL",
                         "articles": [{"title": r["title"], "url": r["url"]} for r in wiki]}
    aozora = aozora_chunks(tok, src.aozora.eval_works, size, src)
    random.Random(src.seed).shuffle(aozora)
    chunks["青空文庫"] = aozora[:n]
    meta["青空文庫"] = {"works": list(src.aozora.eval_works)}
    (raw_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return chunks, meta


def show_forget(chunks: dict, meta: dict, tok, cfg) -> None:
    """片の数・長さを確かめ、メタ情報と例を表示する。"""
    assert all(len(c) == cfg.forget.chunks and all(len(x) == cfg.forget.chunk for x in c) for c in chunks.values())
    print(f"[確認4] OK:どのテキストも {cfg.forget.chunks} 片 × {cfg.forget.chunk} トークン")
    for name, cs in chunks.items():
        print(f"  {name}: 文字数 {sum(len(tok.decode(c)) for c in cs)}  { {k: v for k, v in meta[name].items() if k != 'articles'} }")
        for c in cs[:cfg.show.n]:
            print(f"    例: {tok.decode(c)[:cfg.show.chars]!r}")
    print("  Wikipedia の記事:", "、".join(a["title"] for a in meta["Wikipedia"]["articles"]))


def main() -> None:
    """好みの組と忘却のテキストを作り、確かめて保存する。"""
    path, _, _ = parse_args(sys.argv[1:])
    if path is None:
        raise ConfigError("--config で YAML を指定してください")
    cfg = load_config(path)[0]
    src = load_config(path_of(cfg.source_config))[0]
    log.info("開始: %s", cfg.name)
    tok = load_tokenizer(src.model.base_name, src)
    out_dir = path_of(cfg.paths.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = build_all_pairs(cfg, src)
    check_pairs(pairs, tok, cfg)
    (out_dir / "pref.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    chunks, meta = build_forget(tok, cfg, src)
    show_forget(chunks, meta, tok, cfg)
    (out_dir / "forget_chunks.json").write_text(json.dumps({"tokenizer": src.model.base_name, "chunks": chunks}, ensure_ascii=False), encoding="utf-8")
    log.info("終了: %s", out_dir)


if __name__ == "__main__":
    main()
