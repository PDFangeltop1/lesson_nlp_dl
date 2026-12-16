"""第11回 応用6:DPO の損失に chosen の SFT 損失を α 倍して足す(RPO に近い形)。

L = L_DPO + α × (chosen の文字あたりの交差エントロピー)
講義と同じ条件(β=0.1、300 ステップ、学習率 5e-5)で、DPO だけの場合と比べる。
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402
import lesson10_sft as s  # noqa: E402
import lesson11_rlhf_dpo as L  # noqa: E402

# ==================== 設定 ====================
BETA = 0.1                 # 講義の DPO β=0.1 と同じ
ALPHAS = [0.0, 1.0]        # SFT 損失の重み(0 = 講義の DPO そのもの)


def train_phase(sft, enc: tuple, alpha: float):
    """DPO + α × SFT 損失で学習する(講義の train_phase と同じ手順。ドロップアウトは切る)。"""
    torch.manual_seed(L.SEED)
    policy = copy.deepcopy(sft)
    policy.eval()
    opt = torch.optim.AdamW(policy.parameters(), lr=L.DPO_LR, weight_decay=g.WEIGHT_DECAY)
    xc, yc, xr, yr = enc
    with torch.no_grad():
        ref_c, ref_r = L.seq_logprob(sft, xc, yc), L.seq_logprob(sft, xr, yr)
    name, t0 = f"DPO+SFT α={alpha}", time.time()
    for step in range(L.DPO_STEPS):
        ix = torch.randint(len(xc), (L.DPO_BATCH,))
        pc, pr = L.seq_logprob(policy, xc[ix], yc[ix]), L.seq_logprob(policy, xr[ix], yr[ix])
        dpo, _ = L.dpo_loss(pc, pr, ref_c[ix], ref_r[ix], BETA)
        nll = -pc.sum() / (yc[ix] != s.IGNORE).sum()      # chosen の文字あたりの交差エントロピー
        loss = dpo + alpha * nll
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), g.GRAD_CLIP)
        opt.step()
        if step % L.LOG_INTERVAL == 0 or step == L.DPO_STEPS - 1:
            with torch.no_grad():
                dc = (L.seq_logprob(policy, xc[ix], yc[ix]) - ref_c[ix]).mean().item()
                dr = (L.seq_logprob(policy, xr[ix], yr[ix]) - ref_r[ix]).mean().item()
            print(f"[{name}] step {step:>4}  DPO {dpo.item():.3f}  SFT {nll.item():.3f}  "
                  f"Δlogπ(chosen) {dc:+7.2f}  Δlogπ(rejected) {dr:+8.2f}  ({time.time() - t0:.0f}秒)")
    return policy


def main() -> None:
    """α=0(DPO のみ)と α=1 を学習し、講義と同じ項目で評価する。"""
    base, vocab, _ = g.load_model()
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, pre_val, _ = g.build_data()
    data = s.build_sft_data(LOG_FLAG=False)
    sft = L.get_sft_model(base, data, stoi, pre_train)
    torch.manual_seed(L.SEED)
    pref = L.build_pref_data(sft, data, stoi, vocab)
    enc = L.encode_pairs(pref["train"], stoi)
    results = {"SFT(出発点)": L.val_phase(sft, sft, pref, data, stoi, vocab, pre_val)}
    for a in ALPHAS:
        model = train_phase(sft, enc, a)
        results[f"DPO+SFT α={a}"] = L.val_phase(model, sft, pref, data, stoi, vocab, pre_val)
    keys = list(next(iter(results.values())))
    print(f"\n{'':<24}" + "".join(f"{n:>16}" for n in results))
    for k in keys:
        cells = []
        for n in results:
            v = results[n][k]
            cells.append(f"{v:>16.0%}" if "率" in k else f"{v:>16.3f}" if "損失" in k else f"{v:>+16.2f}")
        print(f"{k:<24}" + "".join(cells))


if __name__ == "__main__":
    main()
