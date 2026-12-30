"""第11回の補講(11b):SFT・DPO で一度も使っていない「長い条文」で、課題D有・D無を評価する(学習はしない)。

実行方法:review_nlp_dl フォルダで(1回の実行で1つのモデルだけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11b_long_articles.py --config dir_lesson_nlp_dl/configs/lesson11b/llmjp/long/0_start.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11b_long_articles.py measure --config <YAML>   # 一部だけ動かして時間を測る(保存しない)

これまでの評価の条文は、ミニGPT の入力の長さに合わせて 100 字以下だけだった(約 140 問)。
ここでは long.min_chars〜max_chars 字の条文を使い、文脈の条文も同じ範囲から選ぶ。
問題の作り方(文脈 5 条、答えの位置を 1〜5 番目に均等に割り当て、D有と D無を同じ条文で作る)は、短い条文と同じ。
"""
from __future__ import annotations

import logging
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import path_of  # noqa: E402
from common.config import ConfigError, load_config, parse_args, setup  # noqa: E402
from common.results import save_result  # noqa: E402
from common.cfg import open_lm  # noqa: E402  open_lm.DEVICE を読むため
from common.cfg.open_lm import init_device, load_model, load_tokenizer  # noqa: E402
from common.cfg.legal_sft import all_heads, law_txt  # noqa: E402
from common.cfg.d_task import unique_hint  # noqa: E402
from lesson11b_open_lm_dpo import gen_result, load_pairs, merge_source, overlay  # noqa: E402
from lesson11b_prepare_data import build_d_pairs  # noqa: E402
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)


def long_items(cfg) -> list[dict]:
    """長い条文の課題D有・D無の問題を作る。ヒントが民法のほかのどの条文とも重ならない条文だけを、答えの条文にする。"""
    arts = [tuple(l.split(" ", 1)) for l in law_txt(cfg).read_text(encoding="utf-8").splitlines()]
    pool = [a for a in arts if cfg.long.min_chars <= len(a[1]) <= cfg.long.max_chars]
    targets = unique_hint(pool, arts, cfg.sft.hint_chars)
    log.info(f"民法 {len(arts)} 条のうち、{cfg.long.min_chars}〜{cfg.long.max_chars} 字は {len(pool)} 条、答えに使えるのは {len(targets)} 条")
    return build_d_pairs(targets, pool, "long", random.Random(cfg.seed), cfg.long.num_ctx, cfg)


def check_items(items: list[dict], cfg) -> None:
    """SFT・DPO で使った条文(文脈もふくむ)と重ならないこと、答えの有無が正しいことを確かめる。"""
    used = {h for p in load_pairs(cfg) for h in [p["head"], *p.get("ctx", [p.get("rejected_head")])]}
    assert cfg.long.min_chars > cfg.sft.max_body_chars, "SFT で使った長さの条文が入ります"
    assert not used & {h for p in items for h in [p["head"], *p["ctx"]]}, "学習・短い条文の評価に使った条文が入っています"
    for p in items:
        assert (p["ctx"][p["answer_pos"] - 1] == p["head"]) if p["task"] == "D有" else p["head"] not in p["ctx"]
    print(f"[確認] OK:{len(items)} 問の条文は、SFT・DPO・短い条文の評価のどれとも重ならない。D有は答えが文脈にあり、D無はない")


def run(cfg, limit: int | None) -> dict:
    """1 つのモデルで D有・D無を解かせる。limit があれば、各課題からその数だけを等間隔に選ぶ(計測用)。"""
    init_device(cfg)
    items = long_items(cfg)
    check_items(items, cfg)
    folder = str(path_of(cfg.paths.models_dir) / (cfg.save_dir or cfg.start_model))
    log.info(f"モデル: {folder}")
    tok, model = load_tokenizer(folder, cfg), load_model(folder, cfg).eval()
    res, real = {}, all_heads(cfg)
    for task in ("D有", "D無"):
        ps = [p for p in items if p["task"] == task]
        total = len(ps)
        ps = ps[::max(1, total // limit)][:limit] if limit else ps
        t0 = time.time()
        r = res[task] = gen_result(model, tok, ps, task, real, cfg)
        sec = time.time() - t0
        r["items"] = [{**{k: p.get(k) for k in ("head", "answer_pos", "ctx")}, "tokens": len(tok(p["prompt"])["input_ids"])} for p in ps]
        n = sorted(x["tokens"] for x in r["items"])
        mem = torch.mps.driver_allocated_memory() / 2**30 if open_lm.DEVICE == "mps" else float("nan")
        print(f"[{cfg.name}] 長い条文 {task}(n={len(ps)})正解率 {r['正解率']:.1%}  種類 {r['種類']}" + (f"  位置ごと {r['位置ごと']}" if "位置ごと" in r else ""))
        print(f"   {sec:.0f}秒(1問 {sec / len(ps):.2f}秒、全 {total} 問なら {sec / len(ps) * total / 60:.1f}分)、プロンプトのトークン数 中央 {n[len(n) // 2]}・最大 {n[-1]}、MPS のメモリ {mem:.1f}GB")
        for p, o in list(zip(ps, r["outputs"]))[:cfg.show.n]:
            print(f"   [例] 正解 {p['chosen'].strip()} / 出力 {o}")
    return res


def main() -> None:
    """--config のモデルを評価して保存する。measure なら一部だけ動かす(保存しない)。"""
    path, _, rest = parse_args(sys.argv[1:])
    if path is None or rest not in ([], ["measure"]):
        raise ConfigError("使い方:--config <YAML> / measure --config <YAML>")
    cfg, run_dir = (load_config(path)[0], None) if rest else setup()
    cfg = overlay(merge_source(load_config(path_of(cfg.dpo_config))[0]), cfg)     # 補講10c の設定 → DPO の設定 → この YAML の順に重ねる
    t0 = time.time()
    res = run(cfg, cfg.measure.eval_n if rest else None)
    if run_dir:
        save_result(run_dir, {"name": cfg.name, "result": res, "config": cfg.to_dict()})
    log.info(f"{cfg.name} 終了({(time.time() - t0) / 60:.1f}分)")


if __name__ == "__main__":
    main()
