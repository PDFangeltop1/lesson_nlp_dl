"""確認問題 基礎3:正解 y を1文字ずらし忘れたバグ(y = x)で学習すると、損失と生成がどうなるかを確かめる。

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson7_q3_no_shift.py --config dir_lesson_nlp_dl/configs/lesson7_answers/q3/no_shift.yaml

結果は data/lesson7_answers_results/q3/<YAML の名前>/ に保存する。
"""
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.data import build_data  # noqa: E402
from common.cfg.minigpt import MiniGPT  # noqa: E402
from common.cfg.train import lr_at, make_optimizer  # noqa: E402
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第7回のファイルと同じログの形


def get_batch_buggy(data: torch.Tensor, cfg):
    """バグ版:y を x と同じ範囲にしてしまう(ずらし忘れ)。"""
    T = cfg.model.block_size
    ix = torch.randint(len(data) - T - 1, (cfg.data.batch_size,))
    x = torch.stack([data[i:i + T] for i in ix])
    return x, x.clone()


def train_phase(train: torch.Tensor, vocab_size: int, cfg) -> tuple[MiniGPT, list]:
    """バグ版のバッチで短く学習する(講義と同じ最適化手法。ステップ数とウォームアップは YAML で短くしてある)。"""
    steps = cfg.train.train_steps
    torch.manual_seed(cfg.seed)
    model = MiniGPT(vocab_size, cfg)
    opt = make_optimizer(model, cfg)
    history = []
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, cfg)
        _, loss = model(*get_batch_buggy(train, cfg))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        if step % cfg.log_interval == 0 or step == steps - 1:
            print(f"step {step:4d}  学習損失(バグ版の正解に対して) {loss.item():.4f}")
            history.append((step, loss.item()))
    return model, history


@torch.no_grad()
def val_phase(model: MiniGPT, val: torch.Tensor, cfg) -> dict:
    """検証データで、バグ版の正解(y=x)と本来の正解(1文字ずらし)の損失を比べる。"""
    model.eval()
    T = cfg.model.block_size
    torch.manual_seed(cfg.seed)
    ix = torch.randint(len(val) - T - 1, (cfg.data.batch_size,))
    x = torch.stack([val[i:i + T] for i in ix])
    y = torch.stack([val[i + 1:i + T + 1] for i in ix])
    buggy, right = model(x, x)[1].item(), model(x, y)[1].item()
    print(f"検証損失:バグ版の正解(y=x) {buggy:.4f} / 本来の正解(次の文字) {right:.4f}")
    return {"val_loss_buggy": buggy, "val_loss_right": right}


@torch.no_grad()
def visualize(model: MiniGPT, vocab: list[str], cfg) -> str:
    """生成例を表示する(greedy にして、モデルの癖をそのまま見る)。"""
    stoi = {c: i for i, c in enumerate(vocab)}
    idx = torch.tensor([[stoi.get(c, 0) for c in cfg.prompt]])
    out = model.generate(idx, cfg.gen_chars, temperature=1.0, top_k=1)[0].tolist()
    text = "".join(vocab[i] for i in out)
    print("生成(greedy):", text)
    return text


def main() -> None:
    """バグ版で学習 → 評価 → 生成 → 結果の保存。"""
    cfg, run_dir = setup()
    train, val, vocab = build_data(cfg)
    model, history = train_phase(train, len(vocab), cfg)
    metrics = val_phase(model, val, cfg)
    text = visualize(model, vocab, cfg)
    save_result(run_dir, {"history": history, **metrics, "sample": text})


if __name__ == "__main__":
    main()
