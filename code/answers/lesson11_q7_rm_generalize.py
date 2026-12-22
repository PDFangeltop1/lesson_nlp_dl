"""第11回 応用7:報酬モデルの汎化を改善する方法を比べる。

講義の設定(事前学習モデルの本体、300 ステップ、学習率 3e-4)と、次の変更を比べる。
  ステップを減らす / 学習率を下げる / 本体を固定して value 層だけ学習 / 本体を SFT モデルにする
評価:学習用の先頭 60 組と評価用 60 組での好みの正解率、Best-of-8 の条文の正解率。
Best-of-8 の候補(SFT モデルのサンプル)は全設定で共通にして、選び方の違いだけを比べる。
実行方法:review_nlp_dl フォルダで。1 回に 1 つの設定を回し(同時に回してよい)、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q7_rm_generalize.py --config dir_lesson_nlp_dl/configs/lesson11_answers/q7/1_lecture.yaml
    (2_steps100.yaml、3_lr3e-5.yaml、4_value_only.yaml、5_sft_body.yaml も同じように回す)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q7_rm_generalize.py     # まとめ
結果は data/lesson11_answers_results/q7/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.minigpt import MiniGPT  # noqa: E402
from common.cfg.legal_sft import encode_example  # noqa: E402  第10回の部品
import lesson11_rlhf_dpo as L  # noqa: E402
from common.cfg.preference import encode_pairs, RewardModel, bt_loss  # noqa: E402  第11回の部品

CONFIG_DIR = CONFIGS_DIR / "lesson11_answers/q7"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ


def train_rm(body: MiniGPT, enc: tuple, cfg) -> RewardModel:
    """講義の train_reward_model と同じ手順で、ステップ数・学習率・固定(cfg.rm)を変えて学習する。"""
    steps, lr, freeze = cfg.rm.steps, cfg.rm.lr, cfg.rm.freeze
    torch.manual_seed(cfg.seed)
    rm = RewardModel(body)
    if freeze:
        for p in rm.body.parameters():
            p.requires_grad_(False)
    rm.train()
    opt = torch.optim.AdamW([p for p in rm.parameters() if p.requires_grad], lr=lr, weight_decay=cfg.train.weight_decay)
    xc, yc, xr, yr = enc
    for _ in range(steps):
        ix = torch.randint(len(xc), (cfg.reward.batch_size,))
        loss = bt_loss(rm(xc[ix], yc[ix]), rm(xr[ix], yr[ix]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), cfg.train.grad_clip)
        opt.step()
    rm.eval()
    return rm


@torch.no_grad()
def pref_acc(rm: RewardModel, pairs: list, stoi: dict, cfg) -> float:
    """r(chosen) > r(rejected) の割合。"""
    xc, yc, xr, yr = encode_pairs(pairs, stoi, cfg)
    return (rm(xc, yc) > rm(xr, yr)).float().mean().item()


@torch.no_grad()
def make_candidates(sft, pairs: list, stoi: dict, itos: list, cfg) -> list:
    """評価用の各質問で、SFT モデルから bon_n 個サンプリングする(全設定で共通)。"""
    EOS = cfg.sft.eos
    torch.manual_seed(cfg.seed)
    cands = []
    for _, p, c, _ in pairs:
        outs = L.sample_answer(sft, p, stoi, itos, L.sample_cfg(cfg), cfg.reward.bon_n, cfg)
        enc = [encode_example(p, a + EOS, stoi, True, cfg) for a in outs]
        cands.append((outs, torch.stack([x for x, _ in enc]), torch.stack([y for _, y in enc]), c.rstrip(EOS)))
    return cands


@torch.no_grad()
def best_of_n(rm: RewardModel, cands: list) -> float:
    """報酬が最大の候補が、条文と一致した割合。"""
    return sum(outs[int(rm(x, y).argmax())] == truth for outs, x, y, truth in cands) / len(cands)


def show_table(rows: list) -> None:
    """設定ごとの好みの正解率と Best-of-8 を表にする。"""
    print(f"\n{'設定':<16}{'train 好み':>10}{'held 好み':>10}{'Best-of-8':>11}{'時間':>8}")
    for r in rows:
        print(f"{r['name']:<16}{r['train']:>10.0%}{r['held']:>10.0%}{r['bon']:>11.0%}{r['sec']:>7.0f}秒")


def main() -> None:
    """--config があれば 1 つの設定で報酬モデルを学習して保存し、なければまとめの表を出す"""
    if "--config" not in sys.argv:
        rows = list(load_results(results_dir_of(CONFIG_DIR)).values())   # YAML の名前の順(1_lecture, 2_steps100, …)
        if rows:
            print(rows[0]["cand_line"])
            show_table(rows)
        return
    cfg, run_dir = setup()
    base, vocab, stoi, _, _, sft, pref = L.prepare(cfg)   # 講義と同じ SFT モデルと好みのデータ
    enc = encode_pairs(pref["train"], stoi, cfg)
    cands = make_candidates(sft, pref["held"], stoi, vocab, cfg)
    first = sum(outs[0] == t for outs, _, _, t in cands) / len(cands)
    oracle = sum(t in outs for outs, _, _, t in cands) / len(cands)
    cand_line = f"候補:評価用 {len(cands)} 問 × {cfg.reward.bon_n} 個。サンプル1個目の正解率 {first:.0%}、8個のどれかが正解 {oracle:.0%}"
    print(cand_line)
    t0 = time.time()
    rm = train_rm(base if cfg.rm.body == "base" else sft, enc, cfg)
    row = {"name": cfg.name, "train": pref_acc(rm, pref["train"][:cfg.eval.n], stoi, cfg),
           "held": pref_acc(rm, pref["held"], stoi, cfg), "bon": best_of_n(rm, cands),
           "sec": time.time() - t0, "cand_line": cand_line}
    show_table([row])
    save_result(run_dir, row)


if __name__ == "__main__":
    main()
