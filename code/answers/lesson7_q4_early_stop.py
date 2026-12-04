"""確認問題 応用4:(a) 早期終了(検証損失が最も低いモデルを保存)、(b) 1つのバッチだけで学習したときの損失。

実行時間:CPU で約7分。
"""
import copy
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402

SEED = 0
PATIENCE = 3              # 検証損失が何回続けて最良を更新しなければ止めるか
ONE_BATCH_STEPS = 300     # (b) 1バッチで学習するステップ数
ONE_BATCH_LOG = 50        # (b) 何ステップごとに表示するか


def train_phase(model: g.MiniGPT, train: torch.Tensor, val: torch.Tensor):
    """(a) 講義と同じ学習。途中評価で検証損失が最良のモデルを保存し、PATIENCE 回更新がなければ止める。"""
    opt = g.make_optimizer(model)
    best = {"val": float("inf"), "step": -1, "state": None}
    bad, t0 = 0, time.time()
    for step in range(g.TRAIN_STEPS):
        for grp in opt.param_groups:
            grp["lr"] = g.lr_at(step)
        _, loss = model(*g.get_batch(train))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), g.GRAD_CLIP)
        opt.step()
        if step % g.LOG_INTERVAL == 0 or step == g.TRAIN_STEPS - 1:
            tr, va = g.estimate_loss(model, train), g.estimate_loss(model, val)
            mark = ""
            if va < best["val"]:
                best = {"val": va, "step": step, "state": copy.deepcopy(model.state_dict())}
                bad, mark = 0, "  ← 最良を更新(保存)"
            else:
                bad += 1
            print(f"step {step:5d}  train {tr:.3f}  val {va:.3f}{mark}  ({time.time() - t0:.0f}秒)")
            if bad >= PATIENCE:
                print(f"{PATIENCE} 回続けて更新なし → step {step} で終了")
                break
    last_state = copy.deepcopy(model.state_dict())
    return best, last_state


@torch.no_grad()
def full_val_loss(model: g.MiniGPT, val: torch.Tensor) -> float:
    """検証データ全体を BLOCK_SIZE ごとに区切った平均損失(講義の val_phase と同じ計算)。"""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(val) - 1, g.BLOCK_SIZE):
        x = val[i:i + g.BLOCK_SIZE].unsqueeze(0)
        y = val[i + 1:i + g.BLOCK_SIZE + 1].unsqueeze(0)
        _, loss = model(x[:, :y.size(1)], y)
        total += loss.item() * y.numel()
        count += y.numel()
    return total / count


def val_phase(vocab_size: int, best: dict, last_state: dict, val: torch.Tensor) -> None:
    """最良のモデル・止めた時点のモデル・講義の最終モデルを、検証データ全体で比べる。"""
    rows = []
    for name, state in [(f"最良(step {best['step']})", best["state"]), ("止めた時点", last_state)]:
        m = g.MiniGPT(vocab_size)
        m.load_state_dict(state)
        rows.append((name, full_val_loss(m, val)))
    if g.MODEL_PATH.exists():
        m, _, _ = g.load_model()
        rows.append(("講義の最終(step 2999)", full_val_loss(m, val)))
    print("\n検証データ全体")
    for name, l in rows:
        print(f"  {name:<20} 損失 {l:.3f}  PPL {math.exp(l):.2f}")


def one_batch_phase(train: torch.Tensor, val: torch.Tensor, vocab_size: int) -> None:
    """(b) 同じ1バッチだけで学習し、そのバッチの損失と検証損失の推移を見る。"""
    torch.manual_seed(SEED)
    model = g.MiniGPT(vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=g.MAX_LR)
    xb, yb = g.get_batch(train)
    print("\n(b) 1つのバッチだけで学習")
    for step in range(ONE_BATCH_STEPS):
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % ONE_BATCH_LOG == 0 or step == ONE_BATCH_STEPS - 1:
            print(f"  step {step:4d}  そのバッチの損失 {loss.item():.4f}  検証損失 {g.estimate_loss(model, val):.3f}")


def main() -> None:
    """(a) 早期終了 → 比較、(b) 1バッチ過学習。"""
    torch.manual_seed(g.SEED)
    train, val, vocab = g.build_data()
    model = g.MiniGPT(len(vocab))
    g.sanity_checks(model, train, len(vocab))   # 講義と乱数の使い方を揃えるため同じ確認を行う
    best, last_state = train_phase(model, train, val)
    val_phase(len(vocab), best, last_state, val)
    one_batch_phase(train, val, len(vocab))


if __name__ == "__main__":
    main()
