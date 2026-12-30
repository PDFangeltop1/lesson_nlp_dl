"""第11回の補講(11b):オープンモデルで報酬モデルを学習し、Best-of-N で回答を選ぶ。

実行方法:review_nlp_dl フォルダで(1回の実行で1つの設定だけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11b_reward_bon.py --config dir_lesson_nlp_dl/configs/lesson11b/llmjp/reward/1_d_posneg_bon8.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11b_reward_bon.py measure --config <YAML>
        # 最初の measure.steps ステップと、候補の生成の一部の時間・メモリだけ測る(保存しない)

やること(第11回の報酬モデル・Best-of-N と同じ考え方を、課題D で)
1. 出発点のモデルで、評価用の質問ごとに回答を reward.bon_n 個サンプリングする(方策の重みは変えない)
2. 同じ重みから始めて、報酬モデル(本体 + スカラーを出す線形層)を Bradley-Terry の損失で学習する
3. 報酬が最大の候補を選び、greedy・サンプル1個・多数決・「どれかが正解」と比べる
   多数決は、報酬モデルを使わない比べる相手(同じ N 個のサンプルから、一番多い回答を選ぶ)
1 を先にするので、方策と報酬モデルを同時にメモリに置かなくてよい。
"""
from __future__ import annotations

import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import path_of  # noqa: E402
from common.config import ConfigError, load_config, parse_args, setup  # noqa: E402
from common.results import save_result  # noqa: E402
from common.cfg import open_lm  # noqa: E402  open_lm.DEVICE を読むため
from common.cfg.open_lm import (encode, free_memory, generate, init_device, load_model, load_tokenizer,  # noqa: E402
                                pad_batch, retry_backward, tokenize_batch)
from common.cfg.legal_eval import score  # noqa: E402
from common.cfg.preference import bt_loss  # noqa: E402
from common.cfg.train import lr_at  # noqa: E402
from lesson11b_open_lm_dpo import encode_pair, load_pairs, merge_source  # noqa: E402  設定・組の読み込み(DPO と同じ)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)


# ==================== 報酬モデル ====================
class RewardModel(nn.Module):
    """オープンモデルの本体 + スカラーを出す線形層。回答の最後のトークン(改行)の位置の隠れ状態から報酬を読む。"""

    def __init__(self, body: nn.Module, hidden: int) -> None:
        super().__init__()
        self.body = body
        self.value = nn.Linear(hidden, 1)
        nn.init.zeros_(self.value.weight)            # 最初はすべての回答に報酬 0 → 最初の損失 = ln 2(第11回と同じ)
        nn.init.zeros_(self.value.bias)

    def forward(self, ids: torch.Tensor, att: torch.Tensor, no_mask: bool) -> torch.Tensor:
        """ids: (B, T) の右詰め。例ごとの報酬 (B,) を返す。"""
        h = self.body(input_ids=ids, attention_mask=None if no_mask else att).last_hidden_state
        r = self.value(h).squeeze(-1)                # 全部の位置で報酬を出し、最後の位置だけを残す
        last = nn.functional.one_hot(att.sum(1) - 1, ids.size(1)).to(r.dtype)
        return (r * last).sum(1)                     # 添字 h[i, last] の逆伝播は、MPS で勾配が異常になることがあるので避ける


def rewards(rm: RewardModel, rows: list, pad_id: int, cfg) -> torch.Tensor:
    """(入力, 正解ラベル) の並びの報酬 (B,) を返す。"""
    ids, _, att = pad_batch(rows, pad_id, cfg)
    return rm(ids, att, cfg.train.no_train_mask)


@torch.no_grad()
def all_rewards(rm: RewardModel, rows: list, pad_id: int, cfg) -> torch.Tensor:
    """たくさんの例の報酬を、長さの近い例をまとめて計算する(CPU のテンソル)。"""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    out = torch.zeros(len(rows))
    for k in range(0, len(order), cfg.eval.logprob_batch):
        ix = order[k:k + cfg.eval.logprob_batch]
        out[ix] = rewards(rm, [rows[i] for i in ix], pad_id, cfg).cpu()
    free_memory()
    return out


def train_reward(rm: RewardModel, enc: list, pad_id: int, cfg, max_steps: int | None = None) -> dict:
    """Bradley-Terry の損失で報酬モデルを学習し、記録を返す。線形層は 0 から始めるので、本体より大きい学習率にする。"""
    t = cfg.train
    rng = random.Random(cfg.seed)
    rm.train()
    rm.body.config.use_cache = False
    rm.body.gradient_checkpointing_enable()
    opt = torch.optim.AdamW([{"params": rm.body.parameters()}, {"params": rm.value.parameters()}], lr=t.max_lr, weight_decay=0.0)
    params = list(rm.parameters())
    steps = max_steps or t.train_steps
    order, hist, retries, t0 = [], [], 0, time.time()
    for step in range(steps):
        while len(order) < t.batch_size:
            order += rng.sample(range(len(enc)), len(enc))
        ix, order = order[:t.batch_size], order[t.batch_size:]
        lr = lr_at(step, cfg, t.train_steps)
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = lr, lr * cfg.reward.head_lr_mult

        def compute() -> float:
            """勾配を空にして、micro_batch 組ずつ順伝播・逆伝播し、このバッチの損失を返す。"""
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for k in range(0, len(ix), t.micro_batch):
                m = ix[k:k + t.micro_batch]
                r = rewards(rm, [enc[i][0] for i in m] + [enc[i][1] for i in m], pad_id, cfg)
                loss = bt_loss(r[:len(m)], r[len(m):]) * len(m) / len(ix)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"ステップ {step + 1}:損失が NaN/inf になりました")
                loss.backward()
                total += loss.item()
            return total

        loss, gnorm, n_retry, ok = retry_backward(compute, params, cfg)
        retries += n_retry
        if not ok:
            raise RuntimeError(f"ステップ {step + 1}:{t.max_retry} 回計算し直しても勾配のノルムが {gnorm:.1f} でした")
        opt.step()
        hist.append({"step": step + 1, "loss": loss, "gnorm": gnorm})
        if (step + 1) % t.empty_cache_every == 0:
            free_memory()
        if (step + 1) % cfg.log.interval == 0 or step + 1 == steps:
            r = hist[-cfg.log.interval:]
            log.info(f"報酬モデル ステップ {step + 1}/{steps}(直近の平均)損失 {sum(h['loss'] for h in r) / len(r):.3f}  "
                     f"勾配のノルム(最大){max(h['gnorm'] for h in r):.1f}  計算し直し {retries}回  経過 {time.time() - t0:.0f}秒")
    rm.eval()
    mem = torch.mps.driver_allocated_memory() / 2**30 if open_lm.DEVICE == "mps" else None
    del opt
    free_memory()
    return {"steps": steps, "sec": time.time() - t0, "retries": retries, "hist": hist, "mem_gb": mem}


# ==================== 候補の生成と選び方 ====================
@torch.no_grad()
def sample_answers(model, tok, prompts: list[str], cfg) -> list[list[str]]:
    """質問ごとに reward.bon_n 個の回答をサンプリングする(改行の手前まで)。"""
    n, outs = cfg.reward.bon_n, []
    stop = [tok.eos_token_id] + tok(cfg.sft.eos, add_special_tokens=False)["input_ids"][-1:]   # 改行が出たら、その回答の生成を止める(速くするため)
    tok.padding_side = "left"                        # 生成は左詰め(open_lm.generate と同じ)
    for k in range(0, len(prompts), cfg.reward.sample_batch):
        enc = tokenize_batch(tok, prompts[k:k + cfg.reward.sample_batch])
        y = model.generate(**enc, max_new_tokens=cfg.eval.max_new_short, do_sample=True, temperature=cfg.reward.temperature,
                           top_k=0, top_p=1.0, num_return_sequences=n, pad_token_id=tok.pad_token_id, eos_token_id=stop)
        texts = [tok.decode(r, skip_special_tokens=True).strip("\n ").split("\n")[0] for r in y[:, enc["input_ids"].shape[1]:]]
        outs += [texts[i:i + n] for i in range(0, len(texts), n)]
        free_memory()
    tok.padding_side = "right"
    return outs


def pick(cands: list[str], r: list[float]) -> dict[str, str]:
    """N 個の候補から、選び方ごとの回答を返す(同点は先に出た候補)。"""
    return {"サンプル1個": cands[0], "多数決": Counter(cands).most_common(1)[0][0], "報酬が最大": cands[max(range(len(r)), key=lambda i: r[i])]}


def bon_result(items: list, greedy: list[str], cands: list[list[str]], rs: list[list[float]], cfg) -> dict:
    """課題ごとに、greedy と、N 個からの選び方ごとの正解率を数える。"""
    res = {}
    for task in dict.fromkeys(p["task"] for p in items):
        ix = [i for i, p in enumerate(items) if p["task"] == task]
        hit = Counter()
        for i in ix:
            ok = lambda o: score(task, items[i]["head"], "", o, cfg)  # noqa: E731,B023
            hit["greedy"] += ok(greedy[i])
            for k, o in pick(cands[i], rs[i]).items():
                hit[k] += ok(o)
            hit["どれかが正解"] += any(map(ok, cands[i]))
        keys = ["greedy", "サンプル1個", "多数決", "報酬が最大", "どれかが正解"]
        res[task] = {"n": len(ix), **{k: hit[k] / len(ix) for k in keys}}
    return res


# ==================== 実行 ====================
def prepare(cfg) -> tuple:
    """出発点のモデル・トークナイザ・組を読む。"""
    init_device(cfg)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    start = str(path_of(cfg.paths.models_dir) / cfg.start_model)
    tok, model = load_tokenizer(start, cfg), load_model(start, cfg).eval()
    pairs = [p for p in load_pairs(cfg) if p["task"] in cfg.tasks]
    train, held = ([p for p in pairs if p["split"] == s] for s in ("train", "held"))
    log.info(f"学習の組 {len(train)}、評価の組 {len(held)}")
    return model, tok, train, held


def to_reward_model(model) -> RewardModel:
    """言語モデルの本体を報酬モデルにする(出力層は使わない)。"""
    return RewardModel(model.get_decoder(), model.config.hidden_size).to(open_lm.DEVICE)


def run(cfg, measure: bool) -> dict:
    """候補の生成 → 報酬モデルの学習 → 選び方の比較。measure なら一部だけ動かして時間を測る。"""
    model, tok, train, held = prepare(cfg)
    if measure:
        held = held[::max(1, len(held) // cfg.measure.eval_n)][:cfg.measure.eval_n]
    prompts, t0 = [p["prompt"] for p in held], time.time()
    greedy = generate(model, tok, prompts, cfg.eval.max_new_short, cfg)
    cands = sample_answers(model, tok, prompts, cfg)
    t_gen = time.time() - t0
    log.info(f"候補の生成:{len(held)} 問 × {cfg.reward.bon_n} 個、{t_gen:.0f}秒")
    rm = to_reward_model(model)
    del model
    free_memory()
    info = train_reward(rm, [encode_pair(tok, p) for p in train], tok.pad_token_id, cfg, cfg.measure.steps if measure else None)
    t0 = time.time()
    acc = {}
    for name, ps in (("train", train[:cfg.measure.eval_n] if measure else train), ("held", held)):
        enc = [encode_pair(tok, p) for p in ps]
        diff = all_rewards(rm, [c for c, _ in enc], tok.pad_token_id, cfg) - all_rewards(rm, [r for _, r in enc], tok.pad_token_id, cfg)
        for task in cfg.tasks:
            d = diff[[i for i, p in enumerate(ps) if p["task"] == task]]
            if len(d):
                acc[f"{name} {task}"] = {"n": len(d), "報酬の正解率": (d > 0).float().mean().item(), "報酬の差の平均": d.mean().item()}
    flat = [encode(tok, p["prompt"], c + cfg.sft.eos, True) for p, cs in zip(held, cands) for c in cs]
    r, n = all_rewards(rm, flat, tok.pad_token_id, cfg).tolist(), cfg.reward.bon_n
    rs = [r[i:i + n] for i in range(0, len(r), n)]
    res = {"reward_acc": acc, "bon": bon_result(held, greedy, cands, rs, cfg), "greedy": greedy, "cands": cands, "rewards": rs}
    print("[報酬の正解率] " + "  ".join(f"{k}(n={v['n']}) {v['報酬の正解率']:.1%}(差 {v['報酬の差の平均']:+.2f})" for k, v in acc.items()))
    for task, v in res["bon"].items():
        print(f"[Best-of-{n}] {task}(n={v['n']}) " + "  ".join(f"{k} {x:.1%}" for k, x in v.items() if k != "n"))
    for p, g, cs, rr in list(zip(held, greedy, cands, rs))[:cfg.reward.show_n]:
        print(f"[例] {p['task']} 正解 {p['chosen'].strip()} / greedy {g} / 候補 " + "、".join(f"{c}({x:+.2f})" for c, x in zip(cs, rr)))
    if measure:
        sec = info["sec"] / info["steps"]
        print(f"[計測] 学習 1ステップ {sec:.2f}秒(本番 {cfg.train.train_steps} ステップで {sec * cfg.train.train_steps / 60:.1f}分)、MPS のメモリ {info['mem_gb'] or float('nan'):.1f}GB、"
              f"候補の生成 1問 {t_gen / len(held):.2f}秒、報酬の計算 {time.time() - t0:.0f}秒")
        print("   損失 " + " ".join(f"{h['loss']:.3f}" for h in info["hist"]) + "  勾配のノルム " + " ".join(f"{h['gnorm']:.1f}" for h in info["hist"]))
    return {"name": cfg.name, "result": res, "train": info, "config": cfg.to_dict()}


def main() -> None:
    """--config があれば1つの設定を実行して保存する。measure なら計測だけ。"""
    path, _, rest = parse_args(sys.argv[1:])
    if path is None or rest not in ([], ["measure"]):
        raise ConfigError("使い方:--config <YAML> / measure --config <YAML>")
    if rest:
        run(merge_source(load_config(path)[0]), True)
        return
    t0 = time.time()
    cfg, run_dir = setup()
    save_result(run_dir, run(merge_source(cfg), False))
    log.info(f"{cfg.name} 終了({(time.time() - t0) / 60:.1f}分)")


if __name__ == "__main__":
    main()
