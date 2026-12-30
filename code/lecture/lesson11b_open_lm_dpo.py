"""第11回の補講(11b):オープンモデル(補講10c で SFT した llm-jp-3-440m)で DPO をする。

実行方法:review_nlp_dl フォルダで(1回の実行で1つの設定だけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11b_open_lm_dpo.py --config dir_lesson_nlp_dl/configs/lesson11b/llmjp/dpo/1_a_dpo_beta0.1.yaml
        # 1つの設定を学習・評価して保存(学習済みのモデルがあれば読み込んで、評価だけする)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11b_open_lm_dpo.py measure --config <YAML>
        # 最初の measure.steps ステップの時間・メモリと、評価の一部の時間だけ測る(保存しない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11b_open_lm_dpo.py summary dir_lesson_nlp_dl/configs/lesson11b/llmjp/dpo
        # 保存した結果をまとめて表にする

やること
- 出発点(start_model)から、好みの組(lesson11b_prepare_data.py が作った pref.jsonl)で DPO か SFT の続きをする
- 第11回との違い:参照モデルの log π は最初に1回だけ計算して取っておく(2つのモデルを同時にメモリに置かない)
- 評価:好みの正解率と log π の変化、生成の正解率(課題A・D有・D無)、補講10c の問題(課題A〜D)、忘却(6種類のテキストの損失)

YAML の source_config は出発点の学習に使った YAML。モデル・課題・評価の設定はそこから読み、この YAML に同じ名前の項目があればこの YAML を使う。
"""
from __future__ import annotations

import json
import logging
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import path_of  # noqa: E402
from common.config import ConfigError, Settings, load_config, parse_args, results_dir_of, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.run_record import saved_train_info, train_config  # noqa: E402
from common.cfg import open_lm  # noqa: E402  open_lm.DEVICE を読むため
from common.cfg.open_lm import (encode, free_memory, generate, init_device, instruct_prompt, load_model, load_tokenizer,  # noqa: E402
                                make_optimizer, pad_batch, retry_backward)
from common.cfg.legal_sft import IGNORE, build_sft_data_abcd  # noqa: E402
from common.cfg.legal_eval import forget_loss, score  # noqa: E402
from common.cfg.d_task import classify  # noqa: E402
from common.cfg.preference import dpo_loss, pref_metrics  # noqa: E402
from common.cfg.train import lr_at  # noqa: E402
from lesson10b_open_lm_sft import val_phase as val_10c  # noqa: E402  補講10c と同じ評価
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)

METHODS = ["start", "dpo", "sft", "dpo_sft"]   # YAML の method に書ける値(dpo_sft:DPO の損失 + train.sft_weight × SFT の損失)
TASKS = ["A", "D有", "D無"]                     # 好みの組の種類
TRAIN_KEYS = ["method", "beta", "tasks", "seed", "start_model", "train"]   # 学習の結果に関わる項目


# ==================== 準備 ====================
def merge_source(cfg) -> Settings:
    """source_config の設定に、この YAML の設定を重ねる(train.max_lr のような 1 つ 1 つの項目ごとに、この YAML を優先する)。"""
    return overlay(load_config(path_of(cfg.source_config))[0], cfg)


def overlay(base, cfg) -> Settings:
    """設定 base に、設定 cfg を項目ごとに重ねる(同じ項目は cfg を優先する)。"""
    out = base.to_dict()
    for k, v in cfg.to_dict().items():
        out[k] = {**out.get(k, {}), **v} if isinstance(v, dict) else v
    return Settings(out)


def load_pairs(cfg) -> list[dict]:
    """好みの組を読む。"""
    return [json.loads(x) for x in path_of(cfg.paths.pref).read_text(encoding="utf-8").splitlines()]


def is_chat(cfg) -> bool:
    """YAML に chat: true があるか(Instruct 版を、チャットの形で評価する。学習はしない)。書いていなければ false。"""
    return cfg.to_dict().get("chat", False)


def encode_pair(tok, p: dict) -> tuple[tuple, tuple]:
    """組を、chosen と rejected の (入力, 正解ラベル) にする。正解ラベルは回答の部分だけ。"""
    return encode(tok, p["prompt"], p["chosen"], True), encode(tok, p["prompt"], p["rejected"], True)


# ==================== log π ====================
def seq_logprob(model, rows: list, pad_id: int, cfg) -> torch.Tensor:
    """回答の部分の対数確率の合計 log π(回答|プロンプト) を、例ごとに返す (B,)。
    第11回の seq_logprob と同じ量。open_lm.token_loss と同じく、正解ラベルのある範囲だけを出力層にかける(メモリのため)。"""
    ids, lab, att = pad_batch(rows, pad_id, cfg)
    h = model.get_decoder()(input_ids=ids, attention_mask=None if cfg.train.no_train_mask else att).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    pos = (y != IGNORE).any(0).nonzero().flatten().tolist()
    lo, hi = pos[0], pos[-1] + 1
    logits = model.get_output_embeddings()(h[:, lo:hi]).float()
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, lo:hi].reshape(-1), ignore_index=IGNORE, reduction="none")
    return -ce.view(len(rows), hi - lo).sum(-1)       # IGNORE の位置の損失は 0


@torch.no_grad()
def all_logprobs(model, enc: list, pad_id: int, cfg) -> tuple[torch.Tensor, torch.Tensor]:
    """全部の組の chosen と rejected の log π を計算する(CPU のテンソル 2 つ)。長さの近い組をまとめて、詰め物を減らす。"""
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0][0]))
    out = torch.zeros(2, len(enc))
    for k in range(0, len(order), cfg.eval.logprob_batch):
        ix = order[k:k + cfg.eval.logprob_batch]
        for side in (0, 1):
            out[side, ix] = seq_logprob(model, [enc[i][side] for i in ix], pad_id, cfg).cpu()
        if (k // cfg.eval.logprob_batch + 1) % cfg.train.empty_cache_every == 0:
            free_memory()                      # MPS のキャッシュをためたまま学習に入ると、課題D で損失が NaN になった(notes/bug_log.md)
    free_memory()
    return out[0], out[1]


# ==================== 確認 ====================
@torch.no_grad()
def sanity_checks(model, tok, pairs: list, enc: list, ref: tuple, cfg) -> None:
    """学習の前に、データ・log π・損失が正しいかを確かめる。"""
    assert getattr(model.config, "attention_dropout", 0.0) == 0.0, "ドロップアウトがあると、方策と参照モデルを同じ条件で比べられない"
    p, (c, r) = pairs[0], enc[0]
    for (x, y), ans in ((c, p["chosen"]), (r, p["rejected"])):
        assert tok.decode([t for t, l in zip(x, y) if l != IGNORE]) == ans, "損失のかかる部分が回答と一致しない"
    print("[確認1] OK:損失のかかる部分は、回答(改行まで)と一致する")
    ix = [next(i for i, q in enumerate(pairs) if q["task"] == t) for t in dict.fromkeys(q["task"] for q in pairs)]
    one = torch.stack([seq_logprob(model, [enc[i][0]], tok.pad_token_id, cfg).cpu()[0] for i in ix])
    diff = (one - ref[0][ix]).abs().max().item()
    assert torch.isfinite(torch.stack(ref)).all() and diff < 0.05, f"まとめて計算した log π と 1 例ずつの log π の差が大きい: {diff}"
    print(f"[確認2] OK:log π は、まとめて計算しても 1 例ずつでもほぼ同じ(差の最大 {diff:.4f})。NaN・inf はない")
    loss, _ = dpo_loss(*(torch.stack([seq_logprob(model, [enc[i][s]], tok.pad_token_id, cfg).cpu()[0] for i in ix]) for s in (0, 1)),
                       ref[0][ix], ref[1][ix], cfg.beta or 0.1)
    assert abs(loss.item() - math.log(2)) < 0.01, f"最初の DPO の損失が ln 2 でない: {loss.item()}"
    print(f"[確認3] OK:学習前の DPO の損失 {loss.item():.4f}(方策と参照モデルが同じなら ln 2 = {math.log(2):.4f})")


# ==================== 学習 ====================
def train_phase(model, tok, enc: list, ref: tuple, cfg, max_steps: int | None = None) -> dict:
    """DPO(method=dpo)、chosen だけの SFT の続き(method=sft)、両方の損失の和(method=dpo_sft)のどれかをする。model の重みを直接更新し、記録を返す。"""
    t = cfg.train
    rng = random.Random(cfg.seed)
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    opt = make_optimizer(model.parameters(), t.max_lr, cfg)
    order, hist, retries, t0 = [], [], 0, time.time()
    steps = max_steps or t.train_steps
    for step in range(steps):
        while len(order) < t.batch_size:
            order += rng.sample(range(len(enc)), len(enc))
        ix, order = order[:t.batch_size], order[t.batch_size:]
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, cfg, t.train_steps)
        n_tok = sum(l != IGNORE for i in ix for l in enc[i][0][1])      # chosen のトークン数(SFT の損失の平均に使う)
        rec = {}

        def compute() -> float:
            """勾配を空にして、micro_batch 組ずつ順伝播・逆伝播し、このバッチの損失を返す。"""
            opt.zero_grad(set_to_none=True)
            total, dc, dr = 0.0, 0.0, 0.0
            for k in range(0, len(ix), t.micro_batch):
                m = ix[k:k + t.micro_batch]
                rc, rr = (ref[s][m].to(open_lm.DEVICE) for s in (0, 1))
                if cfg.method != "sft":
                    lp = seq_logprob(model, [enc[i][0] for i in m] + [enc[i][1] for i in m], tok.pad_token_id, cfg)
                    pc, pr = lp[:len(m)], lp[len(m):]
                    loss = dpo_loss(pc, pr, rc, rr, cfg.beta)[0] * len(m) / len(ix)
                    dr += (pr - rr).sum().item() / len(ix)
                    if cfg.method == "dpo_sft":
                        loss = loss - t.sft_weight * pc.sum() / n_tok        # chosen の確率を直接支える(トークン平均の SFT の損失)
                else:
                    pc = seq_logprob(model, [enc[i][0] for i in m], tok.pad_token_id, cfg)
                    loss = -pc.sum() / n_tok
                if not torch.isfinite(loss):
                    raise RuntimeError(f"ステップ {step + 1}:損失が NaN/inf になりました")
                loss.backward()
                total += loss.item()
                dc += (pc - rc).sum().item() / len(ix)
            rec.update({"loss": total, "Δlogπ(chosen)": dc, "Δlogπ(rejected)": dr if cfg.method != "sft" else None})
            return total

        _, gnorm, n_retry, ok = retry_backward(compute, model.parameters(), cfg)
        retries += n_retry
        if not ok:
            raise RuntimeError(f"ステップ {step + 1}:{t.max_retry} 回計算し直しても勾配のノルムが {gnorm:.1f} でした")
        opt.step()
        hist.append({"step": step + 1, "gnorm": gnorm, **rec})
        if (step + 1) % t.empty_cache_every == 0:
            free_memory()
        if (step + 1) % cfg.log.interval == 0 or step + 1 == steps:
            r = hist[-cfg.log.interval:]
            drs = [h["Δlogπ(rejected)"] for h in r if h["Δlogπ(rejected)"] is not None]
            log.info(f"{cfg.name} ステップ {step + 1}/{steps}(直近の平均)損失 {sum(h['loss'] for h in r) / len(r):.3f}  "
                     f"Δlogπ(chosen) {sum(h['Δlogπ(chosen)'] for h in r) / len(r):+.2f}  "
                     + (f"Δlogπ(rejected) {sum(drs) / len(drs):+.2f}  " if drs else "")
                     + f"勾配のノルム(最大){max(h['gnorm'] for h in r):.1f}  計算し直し {retries}回  経過 {time.time() - t0:.0f}秒")
    model.eval()
    model.config.use_cache = True
    mem = torch.mps.driver_allocated_memory() / 2**30 if open_lm.DEVICE == "mps" else None
    del opt
    free_memory()
    return {"steps": steps, "sec": time.time() - t0, "retries": retries, "hist": hist, "mem_gb": mem}


# ==================== 評価 ====================
def gen_result(model, tok, items: list, task: str, real: set, cfg) -> dict:
    """組のプロンプトに greedy で答えさせ、正解率・間違いの種類・答えの位置ごとの正解率・出力を返す。"""
    outs = generate(model, tok, [p["prompt"] for p in items], cfg.eval.max_new_a if task == "A" else cfg.eval.max_new_short, cfg)
    ok = [score(task, p["head"], p["chosen"].rstrip(cfg.sft.eos), o, cfg) for p, o in zip(items, outs)]
    res = {"n": len(items), "正解率": sum(ok) / len(items), "outputs": outs}
    if task != "A":
        kinds = [classify(o, {"gold": p["head"] if task == "D有" else None, "memory": p["head"], "ctx": p["ctx"]}, real)
                 for p, o in zip(items, outs)]
        res["種類"] = dict(Counter(kinds))
    if task == "D有":
        res["位置ごと"] = {str(k): [sum(o for p, o in zip(items, ok) if p["answer_pos"] == k), sum(p["answer_pos"] == k for p in items)]
                          for k in sorted({p["answer_pos"] for p in items})}
    return res


def evaluate(model, tok, pairs: list, enc: list, ref: tuple, chunks: dict, real: set, cfg, limit: int | None = None) -> dict:
    """好みの正解率・log π の変化・生成の正解率を課題と split ごとに測り、忘却の損失を測る。limit は各グループの上限(measure 用)。"""
    res = {"pref": {}, "gen": {}, "forget": {}}
    for split in ("train", "held"):
        for task in TASKS:
            ix = [i for i, p in enumerate(pairs) if p["split"] == split and p["task"] == task][:limit]
            pc, pr = all_logprobs(model, [enc[i] for i in ix], tok.pad_token_id, cfg)
            res["pref"][f"{split} {task}"] = {"n": len(ix), **pref_metrics(pc, pr, ref[0][ix], ref[1][ix])}
            if split == "held":                                        # 主な数字は、DPO に使っていない条文だけで測る
                res["gen"][task] = gen_result(model, tok, [pairs[i] for i in ix], task, real, cfg)
    for name, cs in chunks.items():
        res["forget"][name] = forget_loss(model, cs[:limit], cfg)
    return res


# ==================== 実行 ====================
def prepare(cfg) -> tuple:
    """モデル(出発点)・トークナイザ・組・片を読み、参照モデルの log π を計算して、確認をする。"""
    if cfg.method not in METHODS or not set(cfg.tasks) <= set(TASKS):
        raise ConfigError(f"method は {METHODS}、tasks は {TASKS} から選びます: {cfg.method} {cfg.tasks}")
    if is_chat(cfg) and cfg.method != "start":
        raise ConfigError("chat: true は評価だけです(method: start にします)")
    init_device(cfg)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    start = cfg.model.instruct_name if is_chat(cfg) else str(path_of(cfg.paths.models_dir) / cfg.start_model)
    tok = load_tokenizer(start, cfg)
    model = load_model(start, cfg).eval()
    pairs = load_pairs(cfg)
    if is_chat(cfg):                           # 質問と回答は同じ。質問の渡し方だけをチャットの形にする
        pairs = [{**p, "prompt": instruct_prompt(tok, p["prompt"], cfg)} for p in pairs]
    enc = [encode_pair(tok, p) for p in pairs]
    chunks = json.loads(path_of(cfg.paths.forget_chunks).read_text(encoding="utf-8"))["chunks"]
    t0 = time.time()
    ref = all_logprobs(model, enc, tok.pad_token_id, cfg)
    log.info(f"参照モデルの log π:{len(enc)} 組、{time.time() - t0:.0f}秒")
    sanity_checks(model, tok, pairs, enc, ref, cfg)
    return model, tok, pairs, enc, ref, chunks


def train_subset(pairs: list, enc: list, ref: tuple, cfg) -> tuple[list, tuple]:
    """学習に使う組(split=train で、課題が cfg.tasks のもの)の入力と、参照モデルの log π を取り出す。"""
    ix = [i for i, p in enumerate(pairs) if p["split"] == "train" and p["task"] in cfg.tasks]
    log.info(f"学習の組 {len(ix)}:{dict(Counter(pairs[i]['task'] for i in ix))}")
    return [enc[i] for i in ix], (ref[0][ix], ref[1][ix])


def run_one(cfg, run_dir: Path) -> None:
    """1つの設定を、学習(必要なら)して評価し、結果を保存する。"""
    t0 = time.time()
    model, tok, pairs, enc, ref, chunks = prepare(cfg)
    info = None
    if cfg.method != "start":
        save_dir = path_of(cfg.paths.models_dir) / cfg.save_dir
        if (save_dir / "config.json").exists():
            info = saved_train_info(cfg, save_dir, TRAIN_KEYS)
            del model
            free_memory()
            model = load_model(str(save_dir), cfg).eval()
            log.info(f"学習済みのモデルを読み込みました: {save_dir}")
        else:
            info = train_phase(model, tok, *train_subset(pairs, enc, ref, cfg), cfg)
            model.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
            (save_dir / cfg.paths.train_info).write_text(json.dumps({"train": info, "config": train_config(cfg, TRAIN_KEYS)}, ensure_ascii=False), encoding="utf-8")
            log.info(f"保存しました: {save_dir}")
    data = build_sft_data_abcd(cfg)
    res = evaluate(model, tok, pairs, enc, ref, chunks, data["real"], cfg)
    res["10c"] = val_10c(model, tok, data, chunks["青空文庫"], cfg, chat=is_chat(cfg))
    save_result(run_dir, {"name": cfg.name, "result": res, "train": info, "config": cfg.to_dict()})
    show([{"name": cfg.name, "result": res, "train": info}])
    log.info(f"{cfg.name} 終了({(time.time() - t0) / 60:.1f}分)")


def measure(cfg) -> None:
    """最初の measure.steps ステップと、評価の一部(各グループ measure.eval_n 件)の時間とメモリを測る(保存しない)。"""
    model, tok, pairs, enc, ref, chunks = prepare(cfg)
    info = train_phase(model, tok, *train_subset(pairs, enc, ref, cfg), cfg, cfg.measure.steps)
    sec = info["sec"] / info["steps"]
    print(f"[計測] {cfg.name}:1ステップ {sec:.2f}秒、本番 {cfg.train.train_steps} ステップの見積もり {sec * cfg.train.train_steps / 60:.1f}分、"
          f"計算し直し {info['retries']}回、MPS のメモリ {info['mem_gb'] or float('nan'):.1f}GB")
    for h in info["hist"]:
        print("   " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in h.items()))
    t0 = time.time()
    evaluate(model, tok, pairs, enc, ref, chunks, set(), cfg, cfg.measure.eval_n)
    print(f"[計測] 評価の一部(各グループ {cfg.measure.eval_n} 件・片)の時間 {time.time() - t0:.1f}秒")


def show(results: list[dict]) -> None:
    """保存した結果を、設定ごとに 1 行の表にする。"""
    pct = lambda x: f"{x:.1%}"  # noqa: E731
    print("\n=== DPO に使っていない条文での生成の正解率と、好みの正解率・log π の変化 ===")
    for r in results:
        res = r["result"]
        print(f"[{r['name']}]")
        for t in TASKS:
            m, g = res["pref"][f"held {t}"], res["gen"][t]
            print(f"  {t:<4}(n={m['n']})生成 {pct(g['正解率'])}  好み {pct(m['好みの正解率'])}(学習の組 {pct(res['pref'][f'train {t}']['好みの正解率'])})  "
                  f"Δlogπ chosen {m['Δlogπ(chosen)']:+.2f} / rejected {m['Δlogπ(rejected)']:+.2f}"
                  + (f"  種類 {g['種類']}" if "種類" in g else "") + (f"  位置ごと {g['位置ごと']}" if "位置ごと" in g else ""))
        print("  忘却  " + "  ".join(f"{k} {v:.3f}" for k, v in res["forget"].items()))
        if "10c" in res:
            print("  補講10c の問題  " + "  ".join(f"{k} {v:.0%}" for k, v in res["10c"]["rate"].items()))


def main() -> None:
    """--config があれば1つの設定を実行する。measure は計測だけ、summary <YAML のフォルダ> は保存した結果の表。"""
    path, _, rest = parse_args(sys.argv[1:])
    if rest[:1] == ["summary"] and len(rest) == 2:
        show(list(load_results(results_dir_of(Path(rest[1]).resolve())).values()))
    elif rest[:1] == ["measure"] and path:
        measure(merge_source(load_config(path)[0]))
    elif path and not rest:
        cfg, run_dir = setup()
        run_one(merge_source(cfg), run_dir)
    else:
        raise ConfigError("使い方:--config <YAML> / measure --config <YAML> / summary <YAML のフォルダ>")


if __name__ == "__main__":
    main()
