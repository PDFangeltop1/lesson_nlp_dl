"""第10回の補講:MPS で勾配が異常に大きくなる原因を切り分ける。

実行方法:review_nlp_dl フォルダで(1回の実行で1つの形だけ)。学習の設定は補講の YAML(マスクあり)から読む
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_mps_check.py 今の形 --config dir_lesson_nlp_dl/configs/lesson10b/qwen_sft/4_mask.yaml
    (A、B も同じように)

やること
- マスクありのデータで、8 例まとめて mps_check.steps ステップ学習する(計算し直しはしない。異常な勾配は上限で切って、そのまま進む)
- 勾配のノルムが mps_check.limit を超えたステップの数を数える
- 形は3つ:
    今の形:損失の位置はスライス、学習中に attention mask を渡さない(本番と同じ)
    A    :損失の位置を真偽値の添字 h[keep] に戻す
    B    :学習中に attention mask を渡す
    C    :1 例ずつ損失を計算して、勾配をためる(今の形と同じ書き方で、バッチの大きさだけ 1。補講10b 応用4、2026-12-22 追加)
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson10b_open_lm_sft as q  # noqa: E402  データの用意(prepare)
from common.cfg import open_lm  # noqa: E402  オープンモデルの部品
from common.cfg.train import lr_at  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.legal_sft import IGNORE  # noqa: E402  第10回の部品
from common.config import ConfigError, Settings, load_config, parse_args  # noqa: E402
from common.paths import ROOT_DIR  # noqa: E402

log = logging.getLogger(__name__)

# ==================== 設定 ====================
VARIANTS = ["今の形", "A", "B", "C"]                  # 試す形
# ステップ数・異常とみなすノルム・結果の保存先は、YAML の mps_check と paths.mps_check_dir に書く


def token_loss_keep(model, ids: torch.Tensor, lab: torch.Tensor, att: torch.Tensor, cfg) -> torch.Tensor:
    """A の形:真偽値の添字 h[keep] で、ラベルのある位置だけ出力層にかける(本番の前の書き方)。"""
    h = model.model(input_ids=ids, attention_mask=None).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    keep = y != IGNORE
    return F.cross_entropy(model.lm_head(h[keep]).float(), y[keep])


def run(variant: str, cfg) -> dict:
    """1つの形で cfg.mps_check.steps ステップ学習し、勾配のノルムを記録する。"""
    if variant == "A":
        open_lm.token_loss = token_loss_keep
    if variant == "B":                                   # 学習中に attention mask を渡す
        d = cfg.to_dict()
        d["train"]["no_train_mask"] = False
        cfg = Settings(d)
    tr = cfg.train
    tok, data, _, _ = q.prepare(cfg)
    rows = [open_lm.encode(tok, p, a, True) for p, a in data["train"]]
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    model = open_lm.load_model(cfg.model.base_name, cfg)
    model.train()
    model.config.use_cache = False
    if tr.to_dict().get("gradient_checkpointing", True):           # 書いていなければ true(今までどおり)
        model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=tr.max_lr, weight_decay=0.0)
    total = tr.epochs * len(rows) // tr.batch_size
    order, norms, losses, t0 = [], [], [], time.time()
    for step in range(cfg.mps_check.steps):
        if len(order) < tr.batch_size:
            idx = list(range(len(rows)))
            rng.shuffle(idx)
            order += idx
        batch = [rows[i] for i in order[:tr.batch_size]]
        order = order[tr.batch_size:]
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, cfg, total)
        opt.zero_grad(set_to_none=True)
        if variant == "C":                               # 1 例ずつ計算し、損失を例の数で割って勾配をためる
            loss = 0.0
            for row in batch:
                l1 = open_lm.token_loss(model, *open_lm.pad_batch([row], tok.pad_token_id, cfg), cfg) / len(batch)
                if not torch.isfinite(l1):
                    break
                l1.backward()
                loss += l1.detach()
            loss = torch.as_tensor(loss)
        else:
            loss = open_lm.token_loss(model, *open_lm.pad_batch(batch, tok.pad_token_id, cfg), cfg)
        if not torch.isfinite(loss):
            log.info(f"{variant} ステップ {step + 1} で損失が NaN/inf になったので止めます")
            break
        if variant != "C":
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip).item()
        opt.step()
        norms.append(gn)
        losses.append(loss.item())
        if (step + 1) % 25 == 0:
            log.info(f"{variant} ステップ {step + 1}/{cfg.mps_check.steps}  損失 {loss.item():.3f}  異常 {sum(n > cfg.mps_check.limit or n != n for n in norms)}回")
    bad = [i + 1 for i, n in enumerate(norms) if not (n <= cfg.mps_check.limit)]
    mem = torch.mps.driver_allocated_memory() / 2**30 if open_lm.DEVICE == "mps" else None   # 終わったときのドライバ側のメモリ(GB)
    return {"variant": variant, "gradient_checkpointing": tr.to_dict().get("gradient_checkpointing", True), "driver_gb": mem, "steps": len(norms), "bad_steps": bad, "max_norm": max(norms) if norms else None,
            "losses": losses, "norms": norms, "sec": time.time() - t0}


def main() -> None:
    """引数の形を1つだけ試し、結果を保存して表示する。"""
    path, _, rest = parse_args(sys.argv[1:])
    variant = rest[0] if rest else ""
    if variant not in VARIANTS:
        raise SystemExit(f"形を1つ指定してください: {VARIANTS}")
    if path is None:
        raise ConfigError("--config で補講の YAML を指定してください(例: configs/lesson10b/qwen_sft/4_mask.yaml)")
    log.info(f"開始: {variant}")
    cfg = load_config(path)[0]
    res = run(variant, cfg)
    out = ROOT_DIR / cfg.paths.mps_check_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{variant}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"[{variant}] {res['steps']} ステップ、ノルムが {cfg.mps_check.limit:.0f} を超えた回数 {len(res['bad_steps'])}"
          f"(ステップ {res['bad_steps'][:20]})、最大 {res['max_norm']:.1f}、時間 {res['sec'] / 60:.1f}分、勾配チェックポイント {res['gradient_checkpointing']}、ドライバ {res['driver_gb']}GB")
    log.info(f"終了: {variant}")


if __name__ == "__main__":
    main()
