"""第11回 基礎4:方策を train()(ドロップアウトあり)にすると、DPO の step 0 の損失が ln 2 からずれるかを測る。

重みは更新しない。SFT モデルの写しを方策にして、参照モデル(eval、ドロップアウトなし)と比べる。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q4_dropout.py --config dir_lesson_nlp_dl/configs/lesson11_answers/q4/dropout.yaml
結果は data/lesson11_answers_results/q4/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402
import lesson11_rlhf_dpo as L  # noqa: E402
from common.cfg.preference import encode_pairs, seq_logprob, dpo_loss  # noqa: E402  第11回の部品



@torch.no_grad()
def measure(policy, ref, enc: tuple, seed: int, cfg) -> tuple[float, float, float]:
    """1バッチで DPO の損失と、Δlogπ(chosen)・Δlogπ(rejected) の平均を返す。"""
    torch.manual_seed(seed)
    xc, yc, xr, yr = (t[:cfg.num_pairs] for t in enc)
    pc, pr = seq_logprob(policy, xc, yc), seq_logprob(policy, xr, yr)
    rc, rr = seq_logprob(ref, xc, yc), seq_logprob(ref, xr, yr)
    loss, _ = dpo_loss(pc, pr, rc, rr, cfg.q_beta)
    return loss.item(), (pc - rc).mean().item(), (pr - rr).mean().item()


def check_phase(cfg) -> dict:
    """eval と train の方策で、step 0 の損失を比べる。"""
    NUM_PAIRS, BETA = cfg.num_pairs, cfg.q_beta
    _, _, stoi, _, _, sft, pref = L.prepare(cfg)        # 講義と同じ SFT モデルと好みのデータ
    enc = encode_pairs(pref["train"], stoi, cfg)
    out = {"train": []}
    policy = copy.deepcopy(sft)
    print(f"ln 2 = {math.log(2):.4f}、β = {BETA}、{NUM_PAIRS} 組")
    policy.eval()
    l, dc, dr = measure(policy, sft, enc, 0, cfg)
    out["eval"] = [l, dc, dr]
    print(f"[eval ] loss {l:.4f}  Δlogπ(chosen) {dc:+.2f}  Δlogπ(rejected) {dr:+.2f}")
    policy.train()
    for k in range(cfg.num_repeats):
        l, dc, dr = measure(policy, sft, enc, k, cfg)
        out["train"].append([l, dc, dr])
        print(f"[train] 乱数{k} loss {l:.4f}  Δlogπ(chosen) {dc:+.2f}  Δlogπ(rejected) {dr:+.2f}")
    return out


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """測定を実行して保存する。"""
    cfg, run_dir = setup()
    save_result(run_dir, check_phase(cfg))
    visualize()


if __name__ == "__main__":
    main()
