"""第8回 応用6:「分類(1回の順伝播)」と「生成(1トークンずつ順伝播)」の計算時間を比べる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q6_cost.py
同じ大きさの Transformer(講義の GPT-2 型、学習なし)で測る。時間の比だけを見る。
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lecture"))
import lesson8_gpt2_vs_llama as gl  # noqa: E402

# ==================== 設定 ====================
VOCAB_SIZE = 904        # 第7回の民法の語彙数
NUM_DOCS = 32           # 一度に処理する文書の数
DOC_LEN = 64            # 文書の長さ(入力)
GEN_LEN = 64            # 生成する長さ
NUM_CLASSES = 3         # 民事・刑事・行政
REPEATS = 3             # 時間を測る回数(最小値を使う)

def check_phase(model):
    """入力と出力の形を確かめる"""
    x = torch.randint(VOCAB_SIZE, (NUM_DOCS, DOC_LEN))
    out = model(x)
    assert out.shape == (NUM_DOCS, DOC_LEN, VOCAB_SIZE)
    print(f"[確認] 出力の形 {tuple(out.shape)}")

@torch.no_grad()
def classify(model, head, x):
    """分類:1回の順伝播で全位置の表現を作り、平均して3クラスに分ける"""
    h = model(x)                       # 本来は最終層の隠れ状態を使う。ここでは時間を測るため出力で代用
    return head(h.mean(1)).argmax(-1)

@torch.no_grad()
def generate(model, x):
    """生成:1トークンずつ順伝播を繰り返す(KV キャッシュなし)"""
    for _ in range(GEN_LEN):
        nxt = model(x[:, -gl.BLOCK_SIZE:])[:, -1].argmax(-1, keepdim=True)
        x = torch.cat([x, nxt], 1)
    return x

def timeit(fn):
    best = float("inf")
    for _ in range(REPEATS):
        t0 = time.time()
        fn()
        best = min(best, time.time() - t0)
    return best

def visualize(model):
    torch.manual_seed(gl.SEED)
    x = torch.randint(VOCAB_SIZE, (NUM_DOCS, DOC_LEN))
    head = torch.nn.Linear(VOCAB_SIZE, NUM_CLASSES)
    tc = timeit(lambda: classify(model, head, x))
    tg = timeit(lambda: generate(model, x))
    print(f"分類({NUM_DOCS}件、順伝播1回)       : {tc * 1000:8.1f} ms")
    print(f"生成({NUM_DOCS}件、{GEN_LEN}トークン)     : {tg * 1000:8.1f} ms(分類の {tg / tc:.0f} 倍)")

def main():
    torch.manual_seed(gl.SEED)
    model = gl.GPT(VOCAB_SIZE, *gl.VARIANTS["GPT-2 型"]).eval()
    check_phase(model)
    visualize(model)

if __name__ == "__main__":
    main()
