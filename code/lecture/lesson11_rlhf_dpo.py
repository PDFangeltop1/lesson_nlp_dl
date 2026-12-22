"""第11回:RLHF と DPO を、民法で学習したミニGPTで小さく試す。

流れ:
  1. 第10回と同じ SFT(マスクあり)をして、出発点のモデル(SFT モデル)を作る
  2. 好みのデータを作る:質問「第N条の条文は。」に対して
       選ばれた回答(chosen)  = 正しい条文
       選ばれなかった回答(rejected)= SFT モデル自身がサンプリングした、間違った回答
  3. 報酬モデル(Bradley-Terry)を学習し、Best-of-N(N 個生成して報酬が最大のものを選ぶ)を試す
  4. DPO で SFT モデルを学習し、「SFT を続けた場合」と比べる

実行方法:review_nlp_dl フォルダで。1 回に 1 つの設定を回し(同時に回してよい)、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11_rlhf_dpo.py --config dir_lesson_nlp_dl/configs/lesson11/rlhf_dpo/1_start.yaml
    (2_sft_continue.yaml、3_dpo_beta0.1.yaml、4_dpo_beta0.5.yaml、5_reward_model.yaml も同じように回す)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson11_rlhf_dpo.py     # まとめ
設定はすべて YAML(configs/lesson11/rlhf_dpo/)に書く。method で何をするかを決める:
    start(SFT モデルをそのまま評価)、sft(SFT 継続)、dpo(DPO。beta を使う)、reward_model(報酬モデルと Best-of-N)
出発点の SFT モデル(models/lesson11/lesson11_sft_mask.pt)がなければ、先に 1 つだけ回して作ってから、残りを同時に回す。
結果は data/lesson11_results/rlhf_dpo/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import copy
import logging
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import Settings, results_dir_of, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.data import build_data  # noqa: E402
from common.cfg.minigpt import MiniGPT, load_model  # noqa: E402
from common.cfg.decoding import generate  # noqa: E402  第9回の部品
import lesson10_sft as s  # noqa: E402
from common.cfg.legal_sft import IGNORE, task_a, build_sft_data, encode_example, make_batches  # noqa: E402  第10回の部品
# 第11回で作った好みの学習の部品(encode_pairs、seq_logprob、RewardModel、bt_loss、dpo_loss)は common/cfg/preference.py にあります
from common.cfg.preference import encode_pairs, seq_logprob, RewardModel, bt_loss, dpo_loss  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

CONFIG_DIR = CONFIGS_DIR / "lesson11/rlhf_dpo"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ
LN2 = math.log(2)               # DPO・報酬モデルの初期損失の期待値(設定ではなく定数)
TABLE_KEYS = ["train 好みの正解率", "held 好みの正解率", "train Δlogπ(chosen)", "train Δlogπ(rejected)",
              "held Δlogπ(chosen)", "held Δlogπ(rejected)", "train 条文の正解率", "held 条文の正解率",
              "SFT未使用 条文の正解率", "事前学習の検証損失"]   # 表に出す項目の順


def sample_cfg(cfg) -> dict:
    """rejected と Best-of-N の候補を作るときの生成の設定。"""
    return {"kind": "sample", "temperature": cfg.pref.sample_temp}


def l10_cfg(cfg) -> Settings:
    """第10回の関数(answer、pretrain_val_loss、train_phase)に渡す設定を作る。
    SFT の学習(train)は sft_train を、評価の数(eval.n)は unused_n を使う。"""
    d = cfg.to_dict()
    d.update(name="SFT", train=d["sft_train"], setting={"mix_rate": 0.0},
             eval={"n": cfg.eval.unused_n, "ppl_batches": cfg.eval.ppl_batches})
    return Settings(d)


# ==================== データ ====================
def get_sft_model(base: MiniGPT, data: dict, stoi: dict, pre_train: torch.Tensor, cfg) -> MiniGPT:
    """第10回と同じ SFT(マスクあり、混合なし、800 ステップ)をする。保存済みなら読み込む。"""
    SFT_PATH = path_of(cfg.paths.models_dir) / cfg.sft_path
    model = copy.deepcopy(base)
    if SFT_PATH.exists():
        model.load_state_dict(torch.load(SFT_PATH)["state_dict"])
        log.info("読み込みました: %s", SFT_PATH)
    else:
        c10 = l10_cfg(cfg)
        X, Y = make_batches(data["train"], stoi, True, c10)
        model, _ = s.train_phase(base, X, Y, pre_train, c10)
        SFT_PATH.parent.mkdir(parents=True, exist_ok=True)  # models/lessonN/ がなければ作る
        torch.save({"state_dict": model.state_dict()}, SFT_PATH)
        log.info("保存しました: %s", SFT_PATH)
    model.eval()
    return model


def sample_answer(model: MiniGPT, prompt: str, stoi: dict, itos: list, gen_cfg: dict, n: int, cfg) -> list[str]:
    """同じプロンプトから n 個の回答を生成する(改行は含めない)。gen_cfg は生成の方法(第9回の形)。"""
    ids = torch.tensor([[stoi[c] for c in prompt]] * n)
    outs = generate(model, ids, gen_cfg, cfg.model.block_size - len(prompt) - 1, stoi[cfg.sft.eos])
    return ["".join(itos[t] for t in o) for o in outs]


def build_pref_data(sft: MiniGPT, data: dict, stoi: dict, itos: list, cfg) -> dict:
    """好みの組(プロンプト, chosen, rejected)を作り、学習用と評価用に分ける。"""
    MAX_TRIES, NUM_HELD, EOS = cfg.pref.max_tries, cfg.pref.num_held, cfg.sft.eos
    rng = random.Random(cfg.seed)
    arts = data["groups"]["SFT学習"][:]
    rng.shuffle(arts)
    pairs, n_fallback = [], 0
    for head, body in arts:
        prompt, chosen = task_a(head, body, cfg)
        rejected = None
        for _ in range(MAX_TRIES):
            out = sample_answer(sft, prompt, stoi, itos, sample_cfg(cfg), 1, cfg)[0]
            if out != body:
                rejected = out + EOS
                break
        if rejected is None:                         # 何回やっても正解しか出ないとき:別の条文の本文で代用
            other = rng.choice([b for _, b in arts if b != body])
            rejected, n_fallback = other + EOS, n_fallback + 1
        pairs.append((head, prompt, chosen, rejected))
    return {"train": pairs[NUM_HELD:], "held": pairs[:NUM_HELD], "n_fallback": n_fallback}


# ==================== 確認 ====================
@torch.no_grad()
def sanity_checks(sft: MiniGPT, base: MiniGPT, pref: dict, stoi: dict, itos: list, cfg) -> None:
    """学習前の確認:データの形、log π の計算、初期損失 = ln 2。"""
    NUM_SHOW, SHOW_CHARS, BETA = cfg.show.num_show, cfg.show.show_chars, cfg.beta if cfg.beta is not None else 0.1
    tr, he = pref["train"], pref["held"]
    assert not {h for h, *_ in tr} & {h for h, *_ in he}
    same = sum(c == r for _, _, c, r in tr + he)
    assert same == 0
    print(f"[確認1] OK:好みの組 学習 {len(tr)}、評価 {len(he)}(条文の重なりなし)。chosen と rejected が同じ組 {same}。"
          f"サンプリングで間違いが出ず、別の条文で代用した組 {pref['n_fallback']}")
    xc, yc, xr, yr = encode_pairs(tr[:2], stoi, cfg)
    lp = seq_logprob(sft, xc, yc)
    p, c = tr[0][1], tr[0][2]
    ids = [stoi[ch] for ch in p + c]
    manual = sum(F.log_softmax(sft(torch.tensor([ids[:k]]))[0][0, -1], -1)[ids[k]].item()
                 for k in range(len(p), len(ids)))
    print(f"[確認2] OK:log π(chosen) をまとめて計算 {lp[0]:.3f}、1文字ずつ足して計算 {manual:.3f}(一致するはず)")
    assert abs(lp[0].item() - manual) < 1e-3
    rm = RewardModel(base).eval()
    l0 = bt_loss(rm(xc, yc), rm(xr, yr)).item()
    print(f"[確認3] OK:報酬モデルの初期損失 {l0:.4f}(期待値 ln 2 = {LN2:.4f}。線形層を 0 で初期化したため)")
    lp_r = seq_logprob(sft, xr, yr)
    l1 = dpo_loss(lp, lp_r, lp, lp_r, BETA)[0].item()
    print(f"[確認4] OK:DPO の初期損失 {l1:.4f}(期待値 ln 2 = {LN2:.4f}。方策 = 参照モデルなので暗黙の報酬の差が 0)")
    assert abs(l0 - LN2) < 1e-6 and abs(l1 - LN2) < 1e-6
    print("[確認5] 好みの組の例(学習用):")
    for head, _, c, r in tr[:NUM_SHOW]:
        print(f"   {head}\n     chosen  : {c.strip()[:SHOW_CHARS]}\n     rejected: {r.strip()[:SHOW_CHARS]}")


# ==================== 学習 ====================
def train_reward_model(base: MiniGPT, enc: tuple, cfg) -> tuple[RewardModel, list]:
    """報酬モデルを Bradley-Terry の損失で学習する。"""
    RM_STEPS, RM_BATCH, LOG_INTERVAL = cfg.reward.steps, cfg.reward.batch_size, cfg.train.log_interval
    torch.manual_seed(cfg.seed)
    rm = RewardModel(base)
    rm.train()
    opt = torch.optim.AdamW(rm.parameters(), lr=cfg.reward.lr, weight_decay=cfg.train.weight_decay)
    xc, yc, xr, yr = enc
    hist, t0 = [], time.time()
    for step in range(RM_STEPS):
        ix = torch.randint(len(xc), (RM_BATCH,))
        loss = bt_loss(rm(xc[ix], yc[ix]), rm(xr[ix], yr[ix]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), cfg.train.grad_clip)
        opt.step()
        hist.append(loss.item())
        if step % LOG_INTERVAL == 0 or step == RM_STEPS - 1:
            print(f"[報酬モデル] step {step:>4}  loss {loss.item():.3f}  ({time.time() - t0:.0f}秒)")
    rm.eval()
    return rm, hist


def train_phase(sft: MiniGPT, enc: tuple, method: str, beta: float, cfg) -> tuple[MiniGPT, list]:
    """SFT モデルから出発して、DPO(method="dpo")か、chosen だけで SFT を続ける(method="sft")。
    ドロップアウトは切る(方策と参照モデルの確率を同じ条件で比べるため)。"""
    DPO_STEPS, DPO_BATCH, LOG_INTERVAL = cfg.dpo.steps, cfg.dpo.batch_size, cfg.train.log_interval
    torch.manual_seed(cfg.seed)
    policy = copy.deepcopy(sft)
    policy.eval()
    ref = sft                                         # 参照モデル(重みは更新しない)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.dpo.lr, weight_decay=cfg.train.weight_decay)
    xc, yc, xr, yr = enc
    with torch.no_grad():
        ref_c, ref_r = seq_logprob(ref, xc, yc), seq_logprob(ref, xr, yr)
    hist, t0 = [], time.time()
    name = f"DPO β={beta}" if method == "dpo" else "SFT継続"
    for step in range(DPO_STEPS):
        ix = torch.randint(len(xc), (DPO_BATCH,))
        pc = seq_logprob(policy, xc[ix], yc[ix])
        if method == "dpo":
            pr = seq_logprob(policy, xr[ix], yr[ix])
            loss, margin = dpo_loss(pc, pr, ref_c[ix], ref_r[ix], beta)
        else:
            n_tok = (yc[ix] != IGNORE).sum()
            loss = -pc.sum() / n_tok                  # chosen の文字あたりの交差エントロピー(第10回の SFT と同じ)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.grad_clip)
        opt.step()
        if step % LOG_INTERVAL == 0 or step == DPO_STEPS - 1:
            with torch.no_grad():
                dc = (seq_logprob(policy, xc[ix], yc[ix]) - ref_c[ix]).mean().item()
                dr = (seq_logprob(policy, xr[ix], yr[ix]) - ref_r[ix]).mean().item()
            hist.append((step, loss.item(), dc, dr))
            print(f"[{name}] step {step:>4}  loss {loss.item():.3f}  "
                  f"Δlogπ(chosen) {dc:+7.2f}  Δlogπ(rejected) {dr:+8.2f}  ({time.time() - t0:.0f}秒)")
    return policy, hist


# ==================== 評価 ====================
def exact_rate(model: MiniGPT, pairs: list, stoi: dict, itos: list, cfg) -> float:
    """greedy の回答が、正しい条文と完全に一致した割合。"""
    outs = [s.answer(model, p, stoi, itos, cfg) for _, p, _, _ in pairs]
    return sum(o == c.rstrip(cfg.sft.eos) for o, (_, _, c, _) in zip(outs, pairs)) / len(pairs)


@torch.no_grad()
def val_phase(model: MiniGPT, ref: MiniGPT, pref: dict, data: dict, stoi: dict, itos: list,
              pre_val: torch.Tensor, cfg) -> dict:
    """好みの正解率(chosen の確率が rejected より高い割合)、log π の変化、条文の正解率、事前学習の検証損失を測る。"""
    EVAL_N = cfg.eval.n
    res = {}
    for key in ["train", "held"]:
        pairs = pref[key][:EVAL_N]
        xc, yc, xr, yr = encode_pairs(pairs, stoi, cfg)
        pc, pr = seq_logprob(model, xc, yc), seq_logprob(model, xr, yr)
        dc, dr = pc - seq_logprob(ref, xc, yc), pr - seq_logprob(ref, xr, yr)
        res[f"{key} 好みの正解率"] = (pc > pr).float().mean().item()   # log π(chosen) > log π(rejected) の割合
        res[f"{key} Δlogπ(chosen)"] = dc.mean().item()
        res[f"{key} Δlogπ(rejected)"] = dr.mean().item()
        res[f"{key} 条文の正解率"] = exact_rate(model, pairs, stoi, itos, cfg)
    unused = [(h, *task_a(h, b, cfg), "") for h, b in data["groups"]["SFT未使用"][:cfg.eval.unused_n]]
    res["SFT未使用 条文の正解率"] = exact_rate(model, unused, stoi, itos, cfg)
    res["事前学習の検証損失"] = s.pretrain_val_loss(model, pre_val, l10_cfg(cfg))
    return res


@torch.no_grad()
def best_of_n(sft: MiniGPT, rm: RewardModel, pref: dict, stoi: dict, itos: list, cfg) -> dict:
    """評価用の質問で、N 個サンプリングして報酬が最大のものを選ぶ。greedy・1個だけのサンプルと比べる。"""
    BON_N, EOS = cfg.reward.bon_n, cfg.sft.eos
    torch.manual_seed(cfg.seed)
    pairs = pref["held"]
    xc, yc, xr, yr = encode_pairs(pairs, stoi, cfg)
    rm_acc = (rm(xc, yc) > rm(xr, yr)).float().mean().item()
    hits = {"greedy": 0, "サンプル1個": 0, f"Best-of-{BON_N}": 0, f"{BON_N}個のどれかが正解": 0}
    for _, p, c, _ in pairs:
        cands = sample_answer(sft, p, stoi, itos, sample_cfg(cfg), BON_N, cfg)
        enc = [encode_example(p, a + EOS, stoi, True, cfg) for a in cands]
        r = rm(torch.stack([x for x, _ in enc]), torch.stack([y for _, y in enc]))
        truth = c.rstrip(EOS)
        hits["greedy"] += s.answer(sft, p, stoi, itos, cfg) == truth
        hits["サンプル1個"] += cands[0] == truth
        hits[f"Best-of-{BON_N}"] += cands[int(r.argmax())] == truth
        hits[f"{BON_N}個のどれかが正解"] += truth in cands
    return {"報酬モデルの好みの正解率": rm_acc, **{k: v / len(pairs) for k, v in hits.items()}}


# ==================== 可視化 ====================
def visualize(results: dict, rm_part: dict | None, num_held: int, eval_n: int) -> None:
    """結果を表にして表示する。rm_part は報酬モデルの結果(なければ表だけ)。"""
    if rm_part:
        rm_hist, bon = rm_part["rm_hist"], rm_part["bon"]
        print(f"\n=== 報酬モデル(評価用の {num_held} 組)===")
        print(f"  学習損失 {rm_hist[0]:.3f} → {rm_hist[-1]:.3f}")
        for k, v in bon.items():
            print(f"  {k:<16} {v:.0%}")
    if not results:
        return
    names = list(results)
    print(f"\n=== DPO と SFT 継続(train = 学習に使った組の先頭 {eval_n}、held = 使わなかった組 {num_held})===")
    print(f"{'':<24}" + "".join(f"{n:>14}" for n in names))
    for k in TABLE_KEYS:
        row = []
        for n in names:
            v = results[n][k]
            row.append(f"{v:>14.0%}" if ("率" in k) else f"{v:>14.3f}" if "損失" in k else f"{v:>+14.2f}")
        print(f"{k:<24}" + "".join(row))


def prepare(cfg) -> tuple:
    """モデルとデータを読み、出発点の SFT モデルと好みのデータを作る(どの設定でも同じものになる)。"""
    torch.manual_seed(cfg.seed)
    base, vocab, _ = load_model(cfg, path_of(cfg.paths.models_dir) / cfg.model_path)
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, pre_val, _ = build_data(cfg)
    data = build_sft_data(cfg, LOG_FLAG=False)
    sft = get_sft_model(base, data, stoi, pre_train, cfg)
    t0 = time.time()
    torch.manual_seed(cfg.seed)                       # SFT を学習した回と読み込んだ回で、サンプリングの結果をそろえる
    pref = build_pref_data(sft, data, stoi, vocab, cfg)
    log.info("好みのデータを作りました(%.0f秒)", time.time() - t0)
    return base, vocab, stoi, pre_val, data, sft, pref


def main() -> None:
    """--config があれば 1 つの設定(method)を実行して保存し、なければ保存した結果をまとめて表にする"""
    if "--config" not in sys.argv:
        rs = list(load_results(results_dir_of(CONFIG_DIR)).values())   # YAML の名前の順(1_start, 2_sft_continue, …)
        if rs:
            rm_part = next((r for r in rs if r["method"] == "reward_model"), None)
            visualize({r["name"]: r["res"] for r in rs if r["method"] != "reward_model"}, rm_part,
                      rs[0]["num_held"], rs[0]["eval_n"])
        return
    cfg, run_dir = setup()
    base, vocab, stoi, pre_val, data, sft, pref = prepare(cfg)
    sanity_checks(sft, base, pref, stoi, vocab, cfg)
    enc = encode_pairs(pref["train"], stoi, cfg)
    out = {"name": cfg.name, "method": cfg.method, "num_held": cfg.pref.num_held, "eval_n": cfg.eval.n}
    if cfg.method == "reward_model":                   # 報酬モデルと Best-of-N
        rm, out["rm_hist"] = train_reward_model(base, enc, cfg)
        out["bon"] = best_of_n(sft, rm, pref, stoi, vocab, cfg)
        visualize({}, out, cfg.pref.num_held, cfg.eval.n)
    else:
        if cfg.method == "start":                      # 出発点の SFT モデルをそのまま評価する
            model, hist = sft, []
        else:                                          # sft(SFT 継続)か dpo
            model, hist = train_phase(sft, enc, cfg.method, cfg.beta if cfg.method == "dpo" else 1.0, cfg)
        out["res"], out["hist"] = val_phase(model, sft, pref, data, stoi, vocab, pre_val, cfg), hist
        visualize({cfg.name: out["res"]}, None, cfg.pref.num_held, cfg.eval.n)
    save_result(run_dir, out)


if __name__ == "__main__":
    main()
