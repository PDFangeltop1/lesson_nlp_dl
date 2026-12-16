"""確認問題 応用5:温度を変えて生成し、文の様子と分布の鋭さ(エントロピー)を比べる。

講義の学習済みモデル(models/lesson7/lesson7_mini_gpt.pt)を使う。学習はしないので check_phase() と visualize() だけを呼ぶ。
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))
import lesson7_mini_gpt as g  # noqa: E402

SEED = 0
PROMPT = "第五百四十一条 "          # 生成の書き出し
SETTINGS = [(0.3, 20), (0.8, 20), (1.5, 20), (1.5, None)]  # (温度, top-k)。None は top-k なし
NUM_SAMPLES = 3                    # 設定ごとの生成数
GEN_CHARS = 60                     # 生成する文字数


@torch.no_grad()
def generate(model, idx, n, temperature, top_k):
    """講義の generate と同じ。ただし top_k=None なら上位の制限をしない。生成した各位置の分布のエントロピーも返す。"""
    ents = []
    for _ in range(n):
        logits, _ = model(idx[:, -g.BLOCK_SIZE:])
        logits = logits[:, -1] / temperature
        if top_k is not None:
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        p = F.softmax(logits, dim=-1)
        ents.append(-(p[p > 0] * p[p > 0].log()).sum().item())
        idx = torch.cat([idx, torch.multinomial(p, 1)], dim=1)
    return idx, sum(ents) / len(ents)


def check_phase():
    """各設定で NUM_SAMPLES 回生成し、文と平均エントロピーを集める。"""
    model, vocab, _ = g.load_model()
    model.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    start = torch.tensor([[stoi.get(c, 0) for c in PROMPT]])
    results = []
    for temp, k in SETTINGS:
        torch.manual_seed(SEED)
        texts, ents = [], []
        for _ in range(NUM_SAMPLES):
            out, e = generate(model, start, GEN_CHARS, temp, k)
            texts.append("".join(vocab[i] for i in out[0].tolist()).replace("\n", "⏎"))
            ents.append(e)
        results.append((temp, k, texts, sum(ents) / len(ents)))
    return results


def visualize(results) -> None:
    """生成例と平均エントロピーを表示する。"""
    for temp, k, texts, ent in results:
        print(f"\n温度 {temp}、top-k {k}  平均エントロピー {ent:.2f} nats")
        for t in texts:
            print("  ", t)


def main() -> None:
    """確認と表示を実行する。"""
    visualize(check_phase())


if __name__ == "__main__":
    main()
