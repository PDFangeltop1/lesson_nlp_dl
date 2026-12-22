"""第11回 応用6:DPO の損失に chosen の SFT 損失を α 倍して足す(RPO に近い形)。

L = L_DPO + α × (chosen の文字あたりの交差エントロピー)
講義と同じ条件(β=0.1、300 ステップ、学習率 5e-5)で、DPO だけの場合と比べる。
実行方法:review_nlp_dl フォルダで。1 回に 1 つの設定を回し(同時に回してよい)、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q6_dpo_sft.py --config dir_lesson_nlp_dl/configs/lesson11_answers/q6/1_start.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q6_dpo_sft.py --config dir_lesson_nlp_dl/configs/lesson11_answers/q6/2_alpha0.0.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q6_dpo_sft.py --config dir_lesson_nlp_dl/configs/lesson11_answers/q6/3_alpha1.0.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q6_dpo_sft.py     # まとめ
結果は data/lesson11_answers_results/q6/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
import lesson11_rlhf_dpo as L  # noqa: E402
from common.cfg.legal_sft import IGNORE  # noqa: E402  第10回の部品
from common.cfg.preference import encode_pairs, seq_logprob, dpo_loss  # noqa: E402  第11回の部品

CONFIG_DIR = CONFIGS_DIR / "lesson11_answers/q6"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ


def train_phase(sft, enc: tuple, alpha: float, cfg):
    """DPO + α × SFT 損失で学習する(講義の train_phase と同じ手順。ドロップアウトは切る)。"""
    BETA, DPO_STEPS, DPO_BATCH, LOG_INTERVAL = cfg.q_beta, cfg.dpo.steps, cfg.dpo.batch_size, cfg.train.log_interval
    torch.manual_seed(cfg.seed)
    policy = copy.deepcopy(sft)
    policy.eval()
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.dpo.lr, weight_decay=cfg.train.weight_decay)
    xc, yc, xr, yr = enc
    with torch.no_grad():
        ref_c, ref_r = seq_logprob(sft, xc, yc), seq_logprob(sft, xr, yr)
    name, t0 = f"DPO+SFT α={alpha}", time.time()
    for step in range(DPO_STEPS):
        ix = torch.randint(len(xc), (DPO_BATCH,))
        pc, pr = seq_logprob(policy, xc[ix], yc[ix]), seq_logprob(policy, xr[ix], yr[ix])
        dpo, _ = dpo_loss(pc, pr, ref_c[ix], ref_r[ix], BETA)
        nll = -pc.sum() / (yc[ix] != IGNORE).sum()      # chosen の文字あたりの交差エントロピー
        loss = dpo + alpha * nll
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.grad_clip)
        opt.step()
        if step % LOG_INTERVAL == 0 or step == DPO_STEPS - 1:
            with torch.no_grad():
                dc = (seq_logprob(policy, xc[ix], yc[ix]) - ref_c[ix]).mean().item()
                dr = (seq_logprob(policy, xr[ix], yr[ix]) - ref_r[ix]).mean().item()
            print(f"[{name}] step {step:>4}  DPO {dpo.item():.3f}  SFT {nll.item():.3f}  "
                  f"Δlogπ(chosen) {dc:+7.2f}  Δlogπ(rejected) {dr:+8.2f}  ({time.time() - t0:.0f}秒)")
    return policy


def show_table(results: dict) -> None:
    """講義と同じ項目で、設定を横に並べた表を表示する。"""
    keys = list(next(iter(results.values())))
    print(f"\n{'':<24}" + "".join(f"{n:>16}" for n in results))
    for k in keys:
        cells = []
        for n in results:
            v = results[n][k]
            cells.append(f"{v:>16.0%}" if "率" in k else f"{v:>16.3f}" if "損失" in k else f"{v:>+16.2f}")
        print(f"{k:<24}" + "".join(cells))


def main() -> None:
    """--config があれば 1 つの設定(alpha が null なら出発点の評価)を実行して保存し、なければまとめの表を出す"""
    if "--config" not in sys.argv:
        rs = list(load_results(results_dir_of(CONFIG_DIR)).values())   # YAML の名前の順(1_start, 2_alpha0.0, 3_alpha1.0)
        if rs:
            show_table({r["name"]: r["res"] for r in rs})
        return
    cfg, run_dir = setup()
    _, vocab, stoi, pre_val, data, sft, pref = L.prepare(cfg)   # 講義と同じ SFT モデルと好みのデータ
    model = sft if cfg.alpha is None else train_phase(sft, encode_pairs(pref["train"], stoi, cfg), cfg.alpha, cfg)
    res = L.val_phase(model, sft, pref, data, stoi, vocab, pre_val, cfg)
    show_table({cfg.name: res})
    save_result(run_dir, {"name": cfg.name, "res": res})


if __name__ == "__main__":
    main()
