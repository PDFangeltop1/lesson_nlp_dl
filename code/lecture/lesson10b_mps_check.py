"""第10回の補講:MPS で勾配が異常に大きくなる原因を切り分ける。

実行方法:review_nlp_dl フォルダで(1回の実行で1つの形だけ)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_mps_check.py 今の形
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_mps_check.py A
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_mps_check.py B

やること
- マスクありのデータで、8 例まとめて STEPS ステップ学習する(計算し直しはしない。異常な勾配は上限で切って、そのまま進む)
- 勾配のノルムが LIMIT を超えたステップの数を数える
- 形は3つ:
    今の形:損失の位置はスライス、学習中に attention mask を渡さない(本番と同じ)
    A    :損失の位置を真偽値の添字 h[keep] に戻す
    B    :学習中に attention mask を渡す
"""
from __future__ import annotations

import json
import logging
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lesson10b_qwen_sft as q  # noqa: E402
import lesson10_sft as s  # noqa: E402

log = logging.getLogger(__name__)

# ==================== 設定 ====================
STEPS = 100                                     # 学習するステップ数
LIMIT = 1000.0                                  # これを超えた勾配のノルムを「異常」と数える(正常時は 40〜120 程度)
VARIANTS = ["今の形", "A", "B"]                  # 試す形
RESULT_DIR = q.g.DATA_DIR / "lesson10b_mps_check"  # 結果(JSON)


def token_loss_keep(model, ids: torch.Tensor, lab: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
    """A の形:真偽値の添字 h[keep] で、ラベルのある位置だけ出力層にかける(本番の前の書き方)。"""
    h = model.model(input_ids=ids, attention_mask=None).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    keep = y != s.IGNORE
    return F.cross_entropy(model.lm_head(h[keep]).float(), y[keep])


def run(variant: str) -> dict:
    """1つの形で STEPS ステップ学習し、勾配のノルムを記録する。"""
    if variant == "A":
        q.token_loss = token_loss_keep
    if variant == "B":
        q.NO_TRAIN_MASK = False
    tok, data, _, _ = q.prepare()
    rows = [q.encode(tok, p, a, True) for p, a in data["train"]]
    torch.manual_seed(q.SEED)
    rng = random.Random(q.SEED)
    model = q.load_model(q.BASE_NAME)
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=q.LR, weight_decay=0.0)
    total = q.EPOCHS * len(rows) // q.BATCH
    order, norms, losses, t0 = [], [], [], time.time()
    for step in range(STEPS):
        if len(order) < q.BATCH:
            idx = list(range(len(rows)))
            rng.shuffle(idx)
            order += idx
        batch = [rows[i] for i in order[:q.BATCH]]
        order = order[q.BATCH:]
        for gr in opt.param_groups:
            gr["lr"] = q.lr_at(step, total)
        opt.zero_grad(set_to_none=True)
        loss = q.token_loss(model, *q.pad_batch(batch, tok.pad_token_id))
        if not torch.isfinite(loss):
            log.info(f"{variant} ステップ {step + 1} で損失が NaN/inf になったので止めます")
            break
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), q.GRAD_CLIP).item()
        opt.step()
        norms.append(gn)
        losses.append(loss.item())
        if (step + 1) % 25 == 0:
            log.info(f"{variant} ステップ {step + 1}/{STEPS}  損失 {loss.item():.3f}  異常 {sum(n > LIMIT or n != n for n in norms)}回")
    bad = [i + 1 for i, n in enumerate(norms) if not (n <= LIMIT)]
    return {"variant": variant, "steps": len(norms), "bad_steps": bad, "max_norm": max(norms) if norms else None,
            "losses": losses, "norms": norms, "sec": time.time() - t0}


def main() -> None:
    """引数の形を1つだけ試し、結果を保存して表示する。"""
    variant = sys.argv[1] if len(sys.argv) > 1 else ""
    if variant not in VARIANTS:
        raise SystemExit(f"形を1つ指定してください: {VARIANTS}")
    log.info(f"開始: {variant}")
    res = run(variant)
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / f"{variant}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"[{variant}] {res['steps']} ステップ、ノルムが {LIMIT:.0f} を超えた回数 {len(res['bad_steps'])}"
          f"(ステップ {res['bad_steps'][:20]})、最大 {res['max_norm']:.1f}、時間 {res['sec'] / 60:.1f}分")
    log.info(f"終了: {variant}")


if __name__ == "__main__":
    main()
