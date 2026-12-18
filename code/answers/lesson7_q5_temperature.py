"""確認問題 応用5:温度を変えて生成し、文の様子と分布の鋭さ(エントロピー)を比べる。

実行方法:review_nlp_dl フォルダで、1 回に 1 つの設定を回し、最後に引数なしでまとめて表示する
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson7_q5_temperature.py --config dir_lesson_nlp_dl/configs/lesson7_answers/q5/temp0.3_top20.yaml
    (temp0.8_top20.yaml、temp1.5_top20.yaml、temp1.5_topnone.yaml も同じように回す)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson7_q5_temperature.py     # まとめ:保存した結果を並べて出す

講義の学習済みモデル(models/lesson7/lesson7_mini_gpt.pt)を使う。学習はしないので check_phase() と visualize() だけを呼ぶ。
結果は data/lesson7_answers_results/q5/<YAML の名前>/ に保存する。
"""
import logging
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.minigpt import load_model  # noqa: E402
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.results import load_results, save_result  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第7回のファイルと同じログの形
CONFIG_DIR = CONFIGS_DIR / "lesson7_answers/q5"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ


@torch.no_grad()
def generate(model, idx, n, temperature, top_k):
    """講義の generate と同じ。ただし top_k=None なら上位の制限をしない。生成した各位置の分布のエントロピーも返す。"""
    ents = []
    for _ in range(n):
        logits, _ = model(idx[:, -model.block_size:])
        logits = logits[:, -1] / temperature
        if top_k is not None:
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        p = F.softmax(logits, dim=-1)
        ents.append(-(p[p > 0] * p[p > 0].log()).sum().item())
        idx = torch.cat([idx, torch.multinomial(p, 1)], dim=1)
    return idx, sum(ents) / len(ents)


def check_phase(cfg) -> dict:
    """YAML の温度と top-k で num_samples 回生成し、文と平均エントロピーを集める。"""
    model, vocab, _ = load_model(cfg, path_of(cfg.paths.models_dir) / cfg.model_path)
    model.eval()
    g = cfg.generation
    stoi = {c: i for i, c in enumerate(vocab)}
    start = torch.tensor([[stoi.get(c, 0) for c in g.prompt]])
    torch.manual_seed(cfg.seed)
    texts, ents = [], []
    for _ in range(g.num_samples):
        out, e = generate(model, start, g.gen_chars, g.temperature, g.top_k)
        texts.append("".join(vocab[i] for i in out[0].tolist()).replace("\n", "⏎"))
        ents.append(e)
    return {"temperature": g.temperature, "top_k": g.top_k, "texts": texts, "entropy": sum(ents) / len(ents)}


def visualize(results: list[dict]) -> None:
    """生成例と平均エントロピーを表示する。"""
    for r in results:
        print(f"\n温度 {r['temperature']}、top-k {r['top_k']}  平均エントロピー {r['entropy']:.2f} nats")
        for t in r["texts"]:
            print("  ", t)


def main() -> None:
    """--config があれば 1 つの設定で生成して保存し、なければ保存した結果を並べて表示する。"""
    if "--config" not in sys.argv:
        results = load_results(results_dir_of(CONFIG_DIR))
        if results:
            visualize(list(results.values()))
        return
    cfg, run_dir = setup()
    r = check_phase(cfg)
    visualize([r])
    save_result(run_dir, r)


if __name__ == "__main__":
    main()
