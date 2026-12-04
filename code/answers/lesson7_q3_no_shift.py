"""確認問題 基礎3:正解 y を1文字ずらし忘れたバグ(y = x)で学習すると、損失と生成がどうなるかを確かめる。"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402

SEED = 0
TRAIN_STEPS = 300        # バグの確認には短い学習で十分
LOG_INTERVAL = 50        # 何ステップごとに損失を表示するか
PROMPT = "第五百四十一条 "  # 生成の書き出し
GEN_CHARS = 40           # 生成する文字数


def get_batch_buggy(data: torch.Tensor, batch_size: int = g.BATCH_SIZE):
    """バグ版:y を x と同じ範囲にしてしまう(ずらし忘れ)。"""
    ix = torch.randint(len(data) - g.BLOCK_SIZE - 1, (batch_size,))
    x = torch.stack([data[i:i + g.BLOCK_SIZE] for i in ix])
    return x, x.clone()


def train_phase(train: torch.Tensor, vocab_size: int) -> g.MiniGPT:
    """バグ版のバッチで短く学習する(講義と同じ最適化手法、学習率スケジュールは TRAIN_STEPS に合わせる)。"""
    g.TRAIN_STEPS, g.WARMUP_STEPS = TRAIN_STEPS, TRAIN_STEPS // 10
    torch.manual_seed(SEED)
    model = g.MiniGPT(vocab_size)
    opt = g.make_optimizer(model)
    for step in range(TRAIN_STEPS):
        for grp in opt.param_groups:
            grp["lr"] = g.lr_at(step)
        _, loss = model(*get_batch_buggy(train))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), g.GRAD_CLIP)
        opt.step()
        if step % LOG_INTERVAL == 0 or step == TRAIN_STEPS - 1:
            print(f"step {step:4d}  学習損失(バグ版の正解に対して) {loss.item():.4f}")
    return model


@torch.no_grad()
def val_phase(model: g.MiniGPT, val: torch.Tensor) -> None:
    """検証データで、バグ版の正解(y=x)と本来の正解(1文字ずらし)の損失を比べる。"""
    model.eval()
    torch.manual_seed(SEED)
    ix = torch.randint(len(val) - g.BLOCK_SIZE - 1, (g.BATCH_SIZE,))
    x = torch.stack([val[i:i + g.BLOCK_SIZE] for i in ix])
    y = torch.stack([val[i + 1:i + g.BLOCK_SIZE + 1] for i in ix])
    print(f"検証損失:バグ版の正解(y=x) {model(x, x)[1].item():.4f} / 本来の正解(次の文字) {model(x, y)[1].item():.4f}")


@torch.no_grad()
def visualize(model: g.MiniGPT, vocab: list[str]) -> None:
    """生成例を表示する(greedy にして、モデルの癖をそのまま見る)。"""
    stoi = {c: i for i, c in enumerate(vocab)}
    idx = torch.tensor([[stoi.get(c, 0) for c in PROMPT]])
    out = model.generate(idx, GEN_CHARS, temperature=1.0, top_k=1)[0].tolist()
    print("生成(greedy):", "".join(vocab[i] for i in out))


def main() -> None:
    """バグ版で学習 → 評価 → 生成。"""
    train, val, vocab = g.build_data()
    model = train_phase(train, len(vocab))
    val_phase(model, val)
    visualize(model, vocab)


if __name__ == "__main__":
    main()
