"""第11回:RLHF と DPO を、民法で学習したミニGPTで小さく試す。

流れ:
  1. 第10回と同じ SFT(マスクあり)をして、出発点のモデル(SFT モデル)を作る
  2. 好みのデータを作る:質問「第N条の条文は。」に対して
       選ばれた回答(chosen)  = 正しい条文
       選ばれなかった回答(rejected)= SFT モデル自身がサンプリングした、間違った回答
  3. 報酬モデル(Bradley-Terry)を学習し、Best-of-N(N 個生成して報酬が最大のものを選ぶ)を試す
  4. DPO で SFT モデルを学習し、「SFT を続けた場合」と比べる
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
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lesson7_mini_gpt as g  # noqa: E402
import lesson9_decoding as d  # noqa: E402
import lesson10_sft as s  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ==================== 設定 ====================
SEED = 0                        # 乱数のシード
SFT_PATH = g.MODELS_DIR / "lesson11" / "lesson11_sft_mask.pt"   # 出発点の SFT モデル(マスクあり)の保存先
NUM_HELD = 60                   # 好みのデータのうち、学習に使わず評価に使う組の数
SAMPLE_TEMP = 1.0               # rejected を作るときのサンプリング温度
MAX_TRIES = 4                   # 間違った回答が出るまでサンプリングを試す回数
# 報酬モデル
RM_STEPS = 300                  # 学習ステップ数
RM_BATCH = 16                   # 1ステップの組の数
RM_LR = 3e-4                    # 学習率
BON_N = 8                       # Best-of-N の N
# DPO と、比較用の SFT 継続
DPO_STEPS = 300                 # 学習ステップ数
DPO_BATCH = 16                  # 1ステップの組の数
DPO_LR = 5e-5                   # 学習率(SFT より小さく)
DPO_BETAS = [0.1, 0.5]          # 比べる β
LOG_INTERVAL = 50               # 何ステップごとにログを出すか
EVAL_N = 60                     # 正解率を測る質問の数(学習に使った組/使わなかった組それぞれ)
NUM_SHOW = 3                    # 表示する例の数
SHOW_CHARS = 40                 # 例を表示する文字数
LN2 = math.log(2)               # DPO・報酬モデルの初期損失の期待値


# ==================== データ ====================
def get_sft_model(base: g.MiniGPT, data: dict, stoi: dict, pre_train: torch.Tensor) -> g.MiniGPT:
    """第10回と同じ SFT(マスクあり、混合なし、800 ステップ)をする。保存済みなら読み込む。"""
    model = copy.deepcopy(base)
    if SFT_PATH.exists():
        model.load_state_dict(torch.load(SFT_PATH)["state_dict"])
        log.info("読み込みました: %s", SFT_PATH)
    else:
        X, Y = s.make_batches(data["train"], stoi, mask_prompt=True)
        model, _ = s.train_phase(base, X, Y, pre_train, 0.0, "SFT")
        SFT_PATH.parent.mkdir(parents=True, exist_ok=True)  # models/lessonN/ がなければ作る
        torch.save({"state_dict": model.state_dict()}, SFT_PATH)
        log.info("保存しました: %s", SFT_PATH)
    model.eval()
    return model


def sample_answer(model: g.MiniGPT, prompt: str, stoi: dict, itos: list, cfg: dict, n: int) -> list[str]:
    """同じプロンプトから n 個の回答を生成する(改行は含めない)。"""
    ids = torch.tensor([[stoi[c] for c in prompt]] * n)
    outs = d.generate(model, ids, cfg, g.BLOCK_SIZE - len(prompt) - 1, stoi[s.EOS])
    return ["".join(itos[t] for t in o) for o in outs]


def build_pref_data(sft: g.MiniGPT, data: dict, stoi: dict, itos: list) -> dict:
    """好みの組(プロンプト, chosen, rejected)を作り、学習用と評価用に分ける。"""
    rng = random.Random(SEED)
    arts = data["groups"]["SFT学習"][:]
    rng.shuffle(arts)
    pairs, n_fallback = [], 0
    for head, body in arts:
        prompt, chosen = s.task_a(head, body)
        rejected = None
        for _ in range(MAX_TRIES):
            out = sample_answer(sft, prompt, stoi, itos, {"kind": "sample", "temperature": SAMPLE_TEMP}, 1)[0]
            if out != body:
                rejected = out + s.EOS
                break
        if rejected is None:                         # 何回やっても正解しか出ないとき:別の条文の本文で代用
            other = rng.choice([b for _, b in arts if b != body])
            rejected, n_fallback = other + s.EOS, n_fallback + 1
        pairs.append((head, prompt, chosen, rejected))
    return {"train": pairs[NUM_HELD:], "held": pairs[:NUM_HELD], "n_fallback": n_fallback}


def encode_pairs(pairs: list, stoi: dict) -> tuple[torch.Tensor, ...]:
    """組を、chosen と rejected の (入力, 正解) にする。プロンプトの位置の正解は IGNORE(第10回と同じ)。"""
    xc, yc = zip(*[s.encode_example(p, c, stoi, True) for _, p, c, _ in pairs])
    xr, yr = zip(*[s.encode_example(p, r, stoi, True) for _, p, _, r in pairs])
    return torch.stack(xc), torch.stack(yc), torch.stack(xr), torch.stack(yr)


# ==================== 確率と報酬 ====================
def seq_logprob(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """回答の部分の対数確率の合計 log π(回答|プロンプト) を、例ごとに返す (B,)。"""
    logits, _ = model(x)
    logp = F.log_softmax(logits, dim=-1)
    mask = y != s.IGNORE
    tok = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (tok * mask).sum(-1)


class RewardModel(nn.Module):
    """報酬モデル:事前学習済みのミニGPTの本体 + スカラーを出す線形層。回答の最後の文字の位置で報酬を読む。"""

    def __init__(self, base: g.MiniGPT) -> None:
        super().__init__()
        self.body = copy.deepcopy(base)
        self.value = nn.Linear(g.D_MODEL, 1)
        nn.init.zeros_(self.value.weight)            # 最初はすべての回答に報酬 0 → 初期損失 = ln 2
        nn.init.zeros_(self.value.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x: (B, T)。y から回答の最後(改行)の位置を求め、その位置の隠れ状態から報酬 (B,) を出す。"""
        b = self.body
        h = b.drop(b.tok_emb(x) + b.pos_emb(torch.arange(x.size(1))))
        for blk in b.blocks:
            h = blk(h)
        h = b.ln_f(h)
        last = (y != s.IGNORE).long().cumsum(-1).argmax(-1)   # 損失がかかる最後の位置(= 改行を予測する位置)
        return self.value(h[torch.arange(x.size(0)), last]).squeeze(-1)


def bt_loss(r_c: torch.Tensor, r_r: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry の損失:-log σ(r(chosen) - r(rejected))。"""
    return -F.logsigmoid(r_c - r_r).mean()


def dpo_loss(pc, pr, rc, rr, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """DPO の損失と、暗黙の報酬の差。pc/pr: 方策の log π、rc/rr: 参照モデルの log π_ref。"""
    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin).mean(), margin


# ==================== 確認 ====================
@torch.no_grad()
def sanity_checks(sft: g.MiniGPT, base: g.MiniGPT, pref: dict, stoi: dict, itos: list) -> None:
    """学習前の確認:データの形、log π の計算、初期損失 = ln 2。"""
    tr, he = pref["train"], pref["held"]
    assert not {h for h, *_ in tr} & {h for h, *_ in he}
    same = sum(c == r for _, _, c, r in tr + he)
    assert same == 0
    print(f"[確認1] OK:好みの組 学習 {len(tr)}、評価 {len(he)}(条文の重なりなし)。chosen と rejected が同じ組 {same}。"
          f"サンプリングで間違いが出ず、別の条文で代用した組 {pref['n_fallback']}")
    xc, yc, xr, yr = encode_pairs(tr[:2], stoi)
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
    l1 = dpo_loss(lp, lp_r, lp, lp_r, DPO_BETAS[0])[0].item()
    print(f"[確認4] OK:DPO の初期損失 {l1:.4f}(期待値 ln 2 = {LN2:.4f}。方策 = 参照モデルなので暗黙の報酬の差が 0)")
    assert abs(l0 - LN2) < 1e-6 and abs(l1 - LN2) < 1e-6
    print("[確認5] 好みの組の例(学習用):")
    for head, _, c, r in tr[:NUM_SHOW]:
        print(f"   {head}\n     chosen  : {c.strip()[:SHOW_CHARS]}\n     rejected: {r.strip()[:SHOW_CHARS]}")


# ==================== 学習 ====================
def train_reward_model(base: g.MiniGPT, enc: tuple) -> tuple[RewardModel, list]:
    """報酬モデルを Bradley-Terry の損失で学習する。"""
    torch.manual_seed(SEED)
    rm = RewardModel(base)
    rm.train()
    opt = torch.optim.AdamW(rm.parameters(), lr=RM_LR, weight_decay=g.WEIGHT_DECAY)
    xc, yc, xr, yr = enc
    hist, t0 = [], time.time()
    for step in range(RM_STEPS):
        ix = torch.randint(len(xc), (RM_BATCH,))
        loss = bt_loss(rm(xc[ix], yc[ix]), rm(xr[ix], yr[ix]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), g.GRAD_CLIP)
        opt.step()
        hist.append(loss.item())
        if step % LOG_INTERVAL == 0 or step == RM_STEPS - 1:
            print(f"[報酬モデル] step {step:>4}  loss {loss.item():.3f}  ({time.time() - t0:.0f}秒)")
    rm.eval()
    return rm, hist


def train_phase(sft: g.MiniGPT, enc: tuple, method: str, beta: float) -> tuple[g.MiniGPT, list]:
    """SFT モデルから出発して、DPO(method="dpo")か、chosen だけで SFT を続ける(method="sft")。
    ドロップアウトは切る(方策と参照モデルの確率を同じ条件で比べるため)。"""
    torch.manual_seed(SEED)
    policy = copy.deepcopy(sft)
    policy.eval()
    ref = sft                                         # 参照モデル(重みは更新しない)
    opt = torch.optim.AdamW(policy.parameters(), lr=DPO_LR, weight_decay=g.WEIGHT_DECAY)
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
            n_tok = (yc[ix] != s.IGNORE).sum()
            loss = -pc.sum() / n_tok                  # chosen の文字あたりの交差エントロピー(第10回の SFT と同じ)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), g.GRAD_CLIP)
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
def exact_rate(model: g.MiniGPT, pairs: list, stoi: dict, itos: list) -> float:
    """greedy の回答が、正しい条文と完全に一致した割合。"""
    outs = [s.answer(model, p, stoi, itos) for _, p, _, _ in pairs]
    return sum(o == c.rstrip(s.EOS) for o, (_, _, c, _) in zip(outs, pairs)) / len(pairs)


@torch.no_grad()
def val_phase(model: g.MiniGPT, ref: g.MiniGPT, pref: dict, data: dict, stoi: dict, itos: list,
              pre_val: torch.Tensor) -> dict:
    """好みの正解率(chosen の確率が rejected より高い割合)、log π の変化、条文の正解率、事前学習の検証損失を測る。"""
    res = {}
    for key in ["train", "held"]:
        pairs = pref[key][:EVAL_N]
        xc, yc, xr, yr = encode_pairs(pairs, stoi)
        pc, pr = seq_logprob(model, xc, yc), seq_logprob(model, xr, yr)
        dc, dr = pc - seq_logprob(ref, xc, yc), pr - seq_logprob(ref, xr, yr)
        res[f"{key} 好みの正解率"] = (pc > pr).float().mean().item()   # log π(chosen) > log π(rejected) の割合
        res[f"{key} Δlogπ(chosen)"] = dc.mean().item()
        res[f"{key} Δlogπ(rejected)"] = dr.mean().item()
        res[f"{key} 条文の正解率"] = exact_rate(model, pairs, stoi, itos)
    unused = [(h, *s.task_a(h, b), "") for h, b in data["groups"]["SFT未使用"][:s.EVAL_N]]
    res["SFT未使用 条文の正解率"] = exact_rate(model, unused, stoi, itos)
    res["事前学習の検証損失"] = s.pretrain_val_loss(model, pre_val)
    return res


@torch.no_grad()
def best_of_n(sft: g.MiniGPT, rm: RewardModel, pref: dict, stoi: dict, itos: list) -> dict:
    """評価用の質問で、N 個サンプリングして報酬が最大のものを選ぶ。greedy・1個だけのサンプルと比べる。"""
    torch.manual_seed(SEED)
    pairs = pref["held"]
    xc, yc, xr, yr = encode_pairs(pairs, stoi)
    rm_acc = (rm(xc, yc) > rm(xr, yr)).float().mean().item()
    hits = {"greedy": 0, "サンプル1個": 0, f"Best-of-{BON_N}": 0, f"{BON_N}個のどれかが正解": 0}
    for _, p, c, _ in pairs:
        cands = sample_answer(sft, p, stoi, itos, {"kind": "sample", "temperature": SAMPLE_TEMP}, BON_N)
        enc = [s.encode_example(p, a + s.EOS, stoi, True) for a in cands]
        r = rm(torch.stack([x for x, _ in enc]), torch.stack([y for _, y in enc]))
        truth = c.rstrip(s.EOS)
        hits["greedy"] += s.answer(sft, p, stoi, itos) == truth
        hits["サンプル1個"] += cands[0] == truth
        hits[f"Best-of-{BON_N}"] += cands[int(r.argmax())] == truth
        hits[f"{BON_N}個のどれかが正解"] += truth in cands
    return {"報酬モデルの好みの正解率": rm_acc, **{k: v / len(pairs) for k, v in hits.items()}}


# ==================== 可視化 ====================
def visualize(results: dict, hists: dict, bon: dict, rm_hist: list) -> None:
    """結果を表にして表示する。"""
    print(f"\n=== 報酬モデル(評価用の {NUM_HELD} 組)===")
    print(f"  学習損失 {rm_hist[0]:.3f} → {rm_hist[-1]:.3f}")
    for k, v in bon.items():
        print(f"  {k:<16} {v:.0%}")
    keys = ["train 好みの正解率", "held 好みの正解率", "train Δlogπ(chosen)", "train Δlogπ(rejected)",
            "held Δlogπ(chosen)", "held Δlogπ(rejected)", "train 条文の正解率", "held 条文の正解率",
            "SFT未使用 条文の正解率", "事前学習の検証損失"]
    names = list(results)
    print(f"\n=== DPO と SFT 継続(train = 学習に使った組の先頭 {EVAL_N}、held = 使わなかった組 {NUM_HELD})===")
    print(f"{'':<24}" + "".join(f"{n:>14}" for n in names))
    for k in keys:
        row = []
        for n in names:
            v = results[n][k]
            row.append(f"{v:>14.0%}" if ("率" in k) else f"{v:>14.3f}" if "損失" in k else f"{v:>+14.2f}")
        print(f"{k:<24}" + "".join(row))


def main() -> None:
    """SFT → 好みのデータ → 報酬モデルと Best-of-N → DPO と SFT 継続の比較。"""
    torch.manual_seed(SEED)
    base, vocab, _ = g.load_model()
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, pre_val, _ = g.build_data()
    data = s.build_sft_data(LOG_FLAG=False)
    sft = get_sft_model(base, data, stoi, pre_train)
    t0 = time.time()
    torch.manual_seed(SEED)                           # SFT を学習した回と読み込んだ回で、サンプリングの結果をそろえる
    pref = build_pref_data(sft, data, stoi, vocab)
    log.info("好みのデータを作りました(%.0f秒)", time.time() - t0)
    sanity_checks(sft, base, pref, stoi, vocab)
    enc = encode_pairs(pref["train"], stoi)

    rm, rm_hist = train_reward_model(base, enc)
    bon = best_of_n(sft, rm, pref, stoi, vocab)

    results, hists = {"SFT(出発点)": val_phase(sft, sft, pref, data, stoi, vocab, pre_val)}, {}
    for method, beta in [("sft", 1.0)] + [("dpo", b) for b in DPO_BETAS]:
        model, hists[(method, beta)] = train_phase(sft, enc, method, beta)
        name = f"DPO β={beta}" if method == "dpo" else "SFT継続"
        results[name] = val_phase(model, sft, pref, data, stoi, vocab, pre_val)
    visualize(results, hists, bon, rm_hist)


if __name__ == "__main__":
    main()
