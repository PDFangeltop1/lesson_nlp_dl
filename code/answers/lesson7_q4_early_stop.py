"""確認問題 応用4:(a) 早期終了(検証損失が最も低いモデルを保存)、(b) 1つのバッチだけで学習したときの損失。

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson7_q4_early_stop.py --config dir_lesson_nlp_dl/configs/lesson7_answers/q4/early_stop.yaml

実行時間:CPU で約7分。結果は data/lesson7_answers_results/q4/<YAML の名前>/ に保存する。
"""
import copy
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson7_mini_gpt as g  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.data import build_data, get_batch  # noqa: E402
from common.cfg.minigpt import MiniGPT, load_model  # noqa: E402
from common.cfg.train import estimate_loss, lr_at, make_optimizer  # noqa: E402
from common.config import setup  # noqa: E402
from common.paths import path_of  # noqa: E402
from common.results import save_result  # noqa: E402



def train_phase(model: MiniGPT, train: torch.Tensor, val: torch.Tensor, cfg):
    """(a) 講義と同じ学習。途中評価で検証損失が最良のモデルを保存し、patience 回更新がなければ止める。"""
    opt = make_optimizer(model, cfg)
    steps = cfg.train.train_steps
    best = {"val": float("inf"), "step": -1, "state": None}
    bad, t0 = 0, time.time()
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, cfg)
        _, loss = model(*get_batch(train, cfg))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        if step % cfg.log_interval == 0 or step == steps - 1:
            tr, va = estimate_loss(model, train, cfg), estimate_loss(model, val, cfg)
            mark = ""
            if va < best["val"]:
                best = {"val": va, "step": step, "state": copy.deepcopy(model.state_dict())}
                bad, mark = 0, "  ← 最良を更新(保存)"
            else:
                bad += 1
            print(f"step {step:5d}  train {tr:.3f}  val {va:.3f}{mark}  ({time.time() - t0:.0f}秒)")
            if bad >= cfg.patience:
                print(f"{cfg.patience} 回続けて更新なし → step {step} で終了")
                break
    last_state = copy.deepcopy(model.state_dict())
    return best, last_state


@torch.no_grad()
def full_val_loss(model: MiniGPT, val: torch.Tensor, cfg) -> float:
    """検証データ全体を block_size ごとに区切った平均損失(講義の val_phase と同じ計算)。"""
    model.eval()
    T = cfg.model.block_size
    total, count = 0.0, 0
    for i in range(0, len(val) - 1, T):
        x = val[i:i + T].unsqueeze(0)
        y = val[i + 1:i + T + 1].unsqueeze(0)
        _, loss = model(x[:, :y.size(1)], y)
        total += loss.item() * y.numel()
        count += y.numel()
    return total / count


def val_phase(vocab_size: int, best: dict, last_state: dict, val: torch.Tensor, cfg) -> dict:
    """最良のモデル・止めた時点のモデル・講義の最終モデルを、検証データ全体で比べる。"""
    rows = []
    for name, state in [(f"最良(step {best['step']})", best["state"]), ("止めた時点", last_state)]:
        m = MiniGPT(vocab_size, cfg)
        m.load_state_dict(state)
        rows.append((name, full_val_loss(m, val, cfg)))
    lecture_path = path_of(cfg.paths.models_dir) / cfg.lecture_model_path
    if lecture_path.exists():
        m, _, _ = load_model(cfg, lecture_path)
        rows.append(("講義の最終(step 2999)", full_val_loss(m, val, cfg)))
    print("\n検証データ全体")
    for name, l in rows:
        print(f"  {name:<20} 損失 {l:.3f}  PPL {math.exp(l):.2f}")
    return dict(rows)


def one_batch_phase(train: torch.Tensor, val: torch.Tensor, vocab_size: int, cfg) -> list:
    """(b) 同じ1バッチだけで学習し、そのバッチの損失と検証損失の推移を見る。"""
    torch.manual_seed(cfg.seed)
    model = MiniGPT(vocab_size, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.max_lr)
    xb, yb = get_batch(train, cfg)
    steps, every = cfg.one_batch.steps, cfg.one_batch.log_interval
    history = []
    print("\n(b) 1つのバッチだけで学習")
    for step in range(steps):
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % every == 0 or step == steps - 1:
            va = estimate_loss(model, val, cfg)
            print(f"  step {step:4d}  そのバッチの損失 {loss.item():.4f}  検証損失 {va:.3f}")
            history.append((step, loss.item(), va))
    return history


def main() -> None:
    """(a) 早期終了 → 比較、(b) 1バッチ過学習 → 結果の保存。"""
    cfg, run_dir = setup()
    torch.manual_seed(cfg.seed)
    train, val, vocab = build_data(cfg)
    model = MiniGPT(len(vocab), cfg)
    g.sanity_checks(model, train, len(vocab), cfg)   # 講義と乱数の使い方を揃えるため同じ確認を行う
    best, last_state = train_phase(model, train, val, cfg)
    full = val_phase(len(vocab), best, last_state, val, cfg)
    one = one_batch_phase(train, val, len(vocab), cfg)
    save_result(run_dir, {"best_step": best["step"], "best_val": best["val"], "full_val": full, "one_batch": one})


if __name__ == "__main__":
    main()
