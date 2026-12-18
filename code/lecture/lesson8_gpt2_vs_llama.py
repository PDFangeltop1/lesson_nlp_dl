"""第8回:GPT-2 型のブロックと Llama 型のブロックを、同じデータ・同じ条件で比べる

Llama 型の変更点(第6回で学んだ部品):
    LayerNorm → RMSNorm、GELU の FFN → SwiGLU(パラメータ数を揃える)、学習型の位置埋め込み → RoPE、バイアスなし
1つずつ入れ替えた場合も比べる。

実行方法:review_nlp_dl フォルダで(先に lesson7_prepare_data.py を実行しておく)。1 回に 1 つの設定を回し、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson8_gpt2_vs_llama.py --config dir_lesson_nlp_dl/configs/lesson8/gpt2_vs_llama/1_gpt2.yaml
    (2_rmsnorm.yaml、3_swiglu.yaml、4_rope.yaml、5_llama.yaml も同じように回す)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson8_gpt2_vs_llama.py     # まとめ:保存した結果から表を出す
実行時間:CPU で 1 つの設定あたり約5〜6分(5種類で約27分)
設定はすべて YAML に書く。結果は data/lesson8_results/gpt2_vs_llama/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import logging
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.data import build_data  # noqa: E402
from common.cfg.train import lr_at  # noqa: E402  学習率(第8回の min_lr_ratio にも対応)
from common.cfg.llama import GPT  # noqa: E402  モデルの定義(RMSNorm・RoPE・SwiGLU)
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR  # noqa: E402
from common.results import load_results, save_result  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第7回のファイルと同じログの形
CONFIG_DIR = CONFIGS_DIR / "lesson8/gpt2_vs_llama"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ


# ==================== 各フェーズ ====================
def batch(data: torch.Tensor, cfg) -> tuple[torch.Tensor, torch.Tensor]:
    """ランダムな位置から入力と1文字ずらした正解を切り出す。"""
    T = cfg.model.block_size
    ix = torch.randint(len(data) - T - 1, (cfg.data.batch_size,))
    w = torch.stack([data[i:i + T + 1] for i in ix])
    return w[:, :-1], w[:, 1:]


def train_phase(train: torch.Tensor, V: int, cfg) -> tuple[GPT, float]:
    """1つの設定で学習し、モデルと学習時間を返す。"""
    tr, name = cfg.train, cfg.name
    torch.manual_seed(cfg.seed)
    model = GPT(V, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tr.max_lr, betas=tuple(tr.betas), weight_decay=tr.weight_decay)
    t0 = time.time()
    for step in range(tr.train_steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, cfg)
        x, y = batch(train, cfg)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
        opt.step()
        if step % cfg.log_interval == 0 or step == tr.train_steps - 1:
            print(f"[{name}] step {step:5d}  loss {loss.item():.3f}  ({time.time() - t0:.0f}秒)")
    return model, time.time() - t0


@torch.no_grad()
def val_phase(model: GPT, data: torch.Tensor, V: int, cfg) -> float:
    """固定した乱数で選んだ eval_batches 個のバッチの平均損失(どのモデルも同じバッチ)。"""
    model.eval()
    torch.manual_seed(cfg.seed + 1)
    losses = [F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1)).item()
              for x, y in (batch(data, cfg) for _ in range(cfg.eval_batches))]
    return sum(losses) / len(losses)


def visualize(rows: list[dict]) -> None:
    """比較の表を表示する。"""
    print(f"\n{'モデル':<10} {'パラメータ数':>10} {'学習損失':>8} {'検証損失':>8} {'検証PPL':>8} {'学習時間':>8}")
    for r in rows:
        print(f"{r['name']:<10} {r['params']:>12,} {r['train_loss']:>9.3f} {r['val_loss']:>9.3f} "
              f"{math.exp(r['val_loss']):>9.2f} {r['seconds']:>7.0f}秒")


def main() -> None:
    """--config があれば 1 つの設定で学習・評価して保存し、なければ保存した結果をまとめて表にする。"""
    if "--config" not in sys.argv:
        results = load_results(results_dir_of(CONFIG_DIR))     # YAML の名前の順(1_gpt2, 2_rmsnorm, ...)
        if results:
            visualize(list(results.values()))
        return
    cfg, run_dir = setup()
    train, val, vocab = build_data(cfg)
    V = len(vocab)
    model, sec = train_phase(train, V, cfg)
    row = {"name": cfg.name, "params": sum(p.numel() for p in model.parameters()),
           "train_loss": val_phase(model, train, V, cfg), "val_loss": val_phase(model, val, V, cfg), "seconds": sec}
    visualize([row])
    save_result(run_dir, row)


if __name__ == "__main__":
    main()
