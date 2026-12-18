"""第8回 応用6:「分類(1回の順伝播)」と「生成(1トークンずつ順伝播)」の計算時間を比べる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q6_cost.py --config dir_lesson_nlp_dl/configs/lesson8_answers/q6/cost.yaml
同じ大きさの Transformer(講義の GPT-2 型、学習なし)で測る。時間の比だけを見る。
結果は data/lesson8_answers_results/q6/<YAML の名前>/ に保存する。
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.llama import GPT  # noqa: E402
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402



def check_phase(model, cfg):
    """入力と出力の形を確かめる"""
    x = torch.randint(cfg.vocab_size, (cfg.num_docs, cfg.doc_len))
    out = model(x)
    assert out.shape == (cfg.num_docs, cfg.doc_len, cfg.vocab_size)
    print(f"[確認] 出力の形 {tuple(out.shape)}")


@torch.no_grad()
def classify(model, head, x):
    """分類:1回の順伝播で全位置の表現を作り、平均して num_classes クラスに分ける"""
    h = model(x)                       # 本来は最終層の隠れ状態を使う。ここでは時間を測るため出力で代用
    return head(h.mean(1)).argmax(-1)


@torch.no_grad()
def generate(model, x, n):
    """生成:1トークンずつ n 回、順伝播を繰り返す(KV キャッシュなし)"""
    for _ in range(n):
        nxt = model(x[:, -model.block_size:])[:, -1].argmax(-1, keepdim=True)
        x = torch.cat([x, nxt], 1)
    return x


def timeit(fn, repeats):
    """fn を repeats 回実行し、いちばん短い時間(秒)を返す"""
    best = float("inf")
    for _ in range(repeats):
        t0 = time.time()
        fn()
        best = min(best, time.time() - t0)
    return best


def visualize(model, cfg) -> dict:
    """分類と生成の時間を測って表示し、結果を返す"""
    torch.manual_seed(cfg.seed)
    x = torch.randint(cfg.vocab_size, (cfg.num_docs, cfg.doc_len))
    head = torch.nn.Linear(cfg.vocab_size, cfg.num_classes)
    tc = timeit(lambda: classify(model, head, x), cfg.repeats)
    tg = timeit(lambda: generate(model, x, cfg.gen_len), cfg.repeats)
    print(f"分類({cfg.num_docs}件、順伝播1回)       : {tc * 1000:8.1f} ms")
    print(f"生成({cfg.num_docs}件、{cfg.gen_len}トークン)     : {tg * 1000:8.1f} ms(分類の {tg / tc:.0f} 倍)")
    return {"classify_ms": tc * 1000, "generate_ms": tg * 1000, "ratio": tg / tc}


def main():
    """確認と時間の測定を実行し、結果を保存する。"""
    cfg, run_dir = setup()
    torch.manual_seed(cfg.seed)
    model = GPT(cfg.vocab_size, cfg).eval()
    check_phase(model, cfg)
    save_result(run_dir, visualize(model, cfg))


if __name__ == "__main__":
    main()
