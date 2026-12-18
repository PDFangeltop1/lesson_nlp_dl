"""第6回:Transformer ブロックで、第5回の「3層で学習が崩壊する」問題が直るかを確かめる
第5回の定義語タスク(甲 売主 乙 買主 … 問 乙 → 買主)を、3層・学習率 3e-3 で学習する。
比べる4つのモデル
    A. 第5回のモデル(1ヘッド Attention + 残差のみ)
    B. ブロック(Multi-head + FFN + 残差)、LayerNorm なし
    C. ブロック + Post-LN(元の Transformer:残差を足した後に正規化)
    D. ブロック + Pre-LN(GPT-2 以降:各部品の前に正規化、最後にも正規化)
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson6_transformer_block.py
"""
import sys
from pathlib import Path
import torch, torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson5_self_attention as L5            # データと第5回のモデルを使う
from lesson6_components import MultiHeadAttention, FFN

# ==================== 設定 ====================
SEEDS         = [0, 1, 2]   # 乱数のシード(崩壊が偶然でないか、複数回試す)
NUM_LAYERS    = 3           # 層の数(第5回で崩壊した設定)
NUM_HEADS     = 4           # ヘッド数
FFN_MULT      = 4           # FFN の中間層の倍率
D_MODEL       = L5.D_MODEL  # 埋め込みの次元(第5回と同じ 64)
LEARNING_RATE = 3e-3        # 学習率(第5回で崩壊した値)
TRAIN_STEPS   = 3000        # 学習ステップ数
SPIKE_WINDOW  = 500         # 最後の何ステップで損失の最大値を見るか
COLLAPSE_LOSS = 0.5         # 最後の区間でこれを超えたら「崩壊」とみなす
L5.NUM_LAYERS, L5.LEARNING_RATE, L5.TRAIN_STEPS = NUM_LAYERS, LEARNING_RATE, TRAIN_STEPS
L5.LOG_INTERVAL = 10 ** 9   # 第5回のコードのログは出さない
SHOW_LAST_ROW = -1          # 可視化:最後の位置(問われた定義語)の重みを表示

# ==================== モデル ====================
class Block(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm                                   # "none" / "post" / "pre"
        self.attn, self.ffn = MultiHeadAttention(D_MODEL, NUM_HEADS), FFN(D_MODEL, FFN_MULT)
        self.ln1, self.ln2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)

    def forward(self, x):
        if self.norm == "pre":
            a, w = self.attn(self.ln1(x)); x = x + a
            x = x + self.ffn(self.ln2(x))
        elif self.norm == "post":
            a, w = self.attn(x); x = self.ln1(x + a)
            x = self.ln2(x + self.ffn(x))
        else:
            a, w = self.attn(x); x = x + a
            x = x + self.ffn(x)
        return x, w

class GPTLike(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.tok = nn.Embedding(len(L5.VOCAB), D_MODEL)
        self.pos = nn.Embedding(L5.SEQ_LEN, D_MODEL)
        self.blocks = nn.ModuleList(Block(norm) for _ in range(NUM_LAYERS))
        self.ln_f = nn.LayerNorm(D_MODEL) if norm == "pre" else nn.Identity()
        self.out = nn.Linear(D_MODEL, len(L5.VOCAB))

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.size(1)))
        weights = []
        for b in self.blocks:
            h, w = b(h); weights.append(w)
        return self.out(self.ln_f(h)[:, -1]), weights

def build_model(kind):
    return L5.Model(use_pos=True) if kind == "A" else GPTLike({"B": "none", "C": "post", "D": "pre"}[kind])

# ==================== 各フェーズ ====================
def train_phase(kind, seed):
    """第5回と同じ学習ループ(L5.train_phase)で学習する"""
    L5.SEED = seed
    torch.manual_seed(seed)
    return L5.train_phase(build_model(kind))

def val_phase(model, val_tensors, history):
    m = L5.val_phase(model, val_tensors)
    m["late_max"] = max(history[-SPIKE_WINDOW:])
    return m

def visualize(results, model, val_examples):
    names = {"A": "A. 第5回(Attentionのみ)", "B": "B. ブロック、LNなし",
             "C": "C. ブロック + Post-LN", "D": "D. ブロック + Pre-LN"}
    print(f"\n{'モデル':<24}" + "".join(f"{'seed'+str(s):>22}" for s in SEEDS) + f"{'崩壊回数':>8}")
    for kind, per_seed in results.items():
        cells = "".join(f"{m['val_acc']:>8.1%} (max {m['late_max']:8.2g})" for m in per_seed)
        n_collapse = sum(m["late_max"] > COLLAPSE_LOSS for m in per_seed)
        print(f"{names[kind]:<24}{cells}{n_collapse:>6}/{len(per_seed)}")
    print(f"(括弧内 = 最後の{SPIKE_WINDOW}ステップの損失の最大値。{COLLAPSE_LOSS} を超えたら崩壊とみなす)")

    toks, ans = val_examples[0]
    x, _ = L5.to_tensor([(toks, ans)])
    model.eval()
    with torch.no_grad():
        logits, weights = model(x)
    print(f"\nD(Pre-LN)の例  入力: {' '.join(toks)}  正解: {ans}  予測: {L5.VOCAB[logits.argmax(-1).item()]}")
    print("最後の位置(問われた定義語)の重み、層・ヘッドごと:")
    print("            " + "".join(f"{t:>5}" for t in toks))
    for li, w in enumerate(weights):
        for hi in range(NUM_HEADS):
            row = w[0, hi, SHOW_LAST_ROW].tolist()
            print(f"  層{li+1} ヘッド{hi+1} " + "".join(f"{v:5.2f}" if v >= L5.WEIGHT_SHOW_MIN else "    ." for v in row))

# ==================== 実行 ====================
def main():
    val_tensors, val_examples = L5.build_data()
    results, last_model = {}, None
    for kind in ["A", "B", "C", "D"]:
        results[kind] = []
        for seed in SEEDS:
            print(f"[{kind} seed {seed}]", end=" ", flush=True)
            model, history = train_phase(kind, seed)
            results[kind].append(val_phase(model, val_tensors, history))
            if kind == "D" and seed == SEEDS[0]:
                last_model = model
    visualize(results, last_model, val_examples)

if __name__ == "__main__":
    main()
