"""第6回 基礎2:初期状態での、層ごとの勾配の大きさを Pre-LN と Post-LN で比べる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson6_q2_grad_by_layer.py
講義の lesson6_transformer_block.py のモデルを import し、学習せずに1バッチだけ逆伝播する。
※ 学習しないので train_phase は省略し、check_phase と visualize だけにしている。
"""
import sys, random, torch, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson6_transformer_block as T6
L5 = T6.L5

# ==================== 設定 ====================
SEED       = 0      # 乱数のシード
NUM_LAYERS = 12     # 層の数
BATCH_SIZE = 128    # 逆伝播に使う例の数
NUM_SEEDS  = 5      # 初期化を変えて平均する回数
KINDS      = {"post": "Post-LN", "pre": "Pre-LN"}
T6.NUM_LAYERS = NUM_LAYERS

# ==================== 各フェーズ ====================
def grad_norms(norm, seed):
    """各ブロックの FFN 出力層(fc2)の重みの勾配ノルムを返す"""
    torch.manual_seed(seed); random.seed(seed)
    model = T6.GPTLike(norm)
    x, y = L5.to_tensor([L5.make_example() for _ in range(BATCH_SIZE)])
    logits, _ = model(x)
    F.cross_entropy(logits, y).backward()
    return [b.ffn.fc2.weight.grad.norm().item() for b in model.blocks]

def check_phase():
    r = {}
    for norm in KINDS:
        runs = [grad_norms(norm, SEED + s) for s in range(NUM_SEEDS)]
        r[norm] = [sum(v) / NUM_SEEDS for v in zip(*runs)]
    return r

def visualize(r):
    print(f"{NUM_LAYERS}層、初期状態、各層の FFN 出力の重みの勾配ノルム({NUM_SEEDS}回の平均)")
    print(f"{'層':>4}" + "".join(f"{KINDS[k]:>10}" for k in r))
    for i in range(NUM_LAYERS):
        print(f"{i+1:>4}" + "".join(f"{r[k][i]:10.4f}" for k in r))
    for k, v in r.items():
        print(f"{KINDS[k]}: 最後の層 / 最初の層 = {v[-1] / v[0]:.2f}")

# ==================== 実行 ====================
def main():
    visualize(check_phase())

if __name__ == "__main__":
    main()
