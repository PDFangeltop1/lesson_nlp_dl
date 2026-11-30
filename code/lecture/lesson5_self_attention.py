"""第5回:Self-Attention で「定義語の参照」を解く
契約書の冒頭で「甲=売主、乙=買主 …」と定義し、最後に「問 乙」と聞かれたら「買主」と答えるタスク。
    入力: 甲 売主 乙 買主 丙 保証人 丁 借主 問 乙   → 正解: 買主
比べる3つのモデル(層の数・次元はすべて同じ):
    1. Self-Attention + 位置埋め込み   (本命)
    2. Self-Attention、位置埋め込みなし (語順が分からない)
    3. 一様な平均(Attention の重みを 1/n に固定。第4回 導出3)
    4. Self-Attention、位置埋め込みなし、因果マスクなし(双方向)
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson5_self_attention.py
"""
import math, random, time
import torch, torch.nn as nn, torch.nn.functional as F

# ==================== 設定 ====================
SEED          = 0       # 乱数のシード
NUM_PAIRS     = 4       # 1つの入力に含める「定義語=意味」の組の数
D_MODEL       = 64      # 埋め込みの次元(= Q・K・V の次元)
NUM_LAYERS    = 2       # Self-Attention 層の数
TRAIN_STEPS   = 3000    # 学習の総ステップ数
LOG_INTERVAL  = 500     # 何ステップごとに損失を表示するか
BATCH_SIZE    = 128     # ミニバッチのサイズ
LEARNING_RATE = 3e-3    # 学習率
NUM_VAL       = 2000    # 検証データの件数
NUM_EXAMPLES_TO_SHOW = 1  # Attention の重みを表示する例の数
WEIGHT_SHOW_MIN = 0.05  # これより小さい重みは「.」で表示する

KEYS   = list("甲乙丙丁戊己庚辛")
VALUES = ["売主", "買主", "貸主", "借主", "賃貸人", "賃借人", "保証人",
          "債権者", "債務者", "委任者", "受任者", "注文者", "請負人"]
QUERY  = "問"
VOCAB  = KEYS + VALUES + [QUERY]
STOI   = {w: i for i, w in enumerate(VOCAB)}
SEQ_LEN = 2 * NUM_PAIRS + 2           # (定義語, 意味) × NUM_PAIRS + 問 + 定義語

# ==================== データ ====================
def make_example():
    """1つの例:トークン列と正解(意味の単語)を返す"""
    keys = random.sample(KEYS, NUM_PAIRS)
    vals = random.sample(VALUES, NUM_PAIRS)
    q = random.randrange(NUM_PAIRS)
    tokens = [w for kv in zip(keys, vals) for w in kv] + [QUERY, keys[q]]
    return tokens, vals[q]

def to_tensor(examples):
    x = torch.tensor([[STOI[w] for w in toks] for toks, _ in examples])
    y = torch.tensor([STOI[v] for _, v in examples])
    return x, y

def build_data():
    """検証データだけ固定で作る(学習データは毎ステップ新しく作る)"""
    random.seed(SEED + 1)
    val = [make_example() for _ in range(NUM_VAL)]
    return to_tensor(val), val

# ==================== モデル ====================
class SelfAttention(nn.Module):
    """1ヘッドの Self-Attention。causal=True なら因果マスクをかける。
       uniform=True なら重みを 1/(見られる数) に固定する"""
    def __init__(self, d, uniform=False, causal=True):
        super().__init__()
        self.Wq, self.Wk, self.Wv = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.Wo = nn.Linear(d, d, bias=False)
        self.uniform, self.causal = uniform, causal

    def forward(self, x):                                   # x: (B, n, d)
        n = x.size(1)
        Q, K, V = self.Wq(x), self.Wk(x), self.Wv(x)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))   # (B, n, n)
        if self.uniform:
            scores = torch.zeros_like(scores)
        if self.causal:
            mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=x.device))
            scores = scores.masked_fill(~mask, float("-inf"))
        w = scores.softmax(dim=-1)                          # 各行の和が1
        return self.Wo(w @ V), w

class Model(nn.Module):
    def __init__(self, use_pos=True, uniform=False, causal=True):
        super().__init__()
        self.tok = nn.Embedding(len(VOCAB), D_MODEL)
        self.pos = nn.Embedding(SEQ_LEN, D_MODEL) if use_pos else None
        self.layers = nn.ModuleList(SelfAttention(D_MODEL, uniform, causal) for _ in range(NUM_LAYERS))
        self.out = nn.Linear(D_MODEL, len(VOCAB))

    def forward(self, x):
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.size(1), device=x.device))
        weights = []
        for layer in self.layers:
            a, w = layer(h)
            h = h + a                                       # 残差接続(第6回で詳しく)
            weights.append(w)
        return self.out(h[:, -1]), weights                  # 最後の位置(定義語の問い)で予測

# ==================== 各フェーズ ====================
def train_phase(model):
    """学習:毎ステップ新しい例を作って学習し、学習済みモデルと損失の履歴を返す"""
    random.seed(SEED); torch.manual_seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history = []
    model.train()
    t0 = time.perf_counter()
    for step in range(TRAIN_STEPS):
        x, y = to_tensor([make_example() for _ in range(BATCH_SIZE)])
        logits, _ = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        history.append(loss.item())
        if step % LOG_INTERVAL == 0:
            print(f"  step {step:5d}  loss {loss.item():.4f}")
    print(f"  学習時間 {time.perf_counter() - t0:.0f}秒")
    return model, history

def val_phase(model, val_tensors):
    """評価:検証データでの損失と正解率"""
    x, y = val_tensors
    model.eval()
    with torch.no_grad():
        logits, _ = model(x)
        loss = F.cross_entropy(logits, y).item()
        acc = (logits.argmax(-1) == y).float().mean().item()
    return {"val_loss": loss, "val_acc": acc}

def visualize(results, model, val_examples):
    """正解率の比較表と、本命モデルの Attention の重みを表示する"""
    print(f"\n{'モデル':<28}{'val_loss':>9}{'正解率':>9}")
    for name, m in results.items():
        print(f"{name:<28}{m['val_loss']:9.3f}{m['val_acc']:9.1%}")
    print(f"(当て推量の正解率 = 1/{NUM_PAIRS} = {1/NUM_PAIRS:.1%})")

    model.eval()
    for toks, ans in val_examples[:NUM_EXAMPLES_TO_SHOW]:
        x, _ = to_tensor([(toks, ans)])
        with torch.no_grad():
            logits, weights = model(x)
        print(f"\n入力: {' '.join(toks)}   正解: {ans}   予測: {VOCAB[logits.argmax(-1).item()]}")
        for li, w in enumerate(weights):
            print(f"\n  第{li + 1}層の Attention の重み(行 = Query の位置、列 = Key の位置)")
            print("          " + "".join(f"{t:>5}" for t in toks))
            for i, t in enumerate(toks):
                row = w[0, i].tolist()
                cells = "".join(f"{v:5.2f}" if v >= WEIGHT_SHOW_MIN else "    ." for v in row)
                print(f"  {t:>5}  " + cells)

# ==================== 実行 ====================
def main():
    torch.manual_seed(SEED)
    val_tensors, val_examples = build_data()
    configs = {
        "1. Attention + 位置埋め込み": dict(use_pos=True, uniform=False),
        "2. Attention、位置なし":     dict(use_pos=False, uniform=False),
        "3. 一様な平均 + 位置埋め込み": dict(use_pos=True, uniform=True),
        "4. Attention、位置なし、マスクなし": dict(use_pos=False, uniform=False, causal=False),
    }
    results, models = {}, {}
    for name, cfg in configs.items():
        print(f"[{name}]")
        torch.manual_seed(SEED)
        model, history = train_phase(Model(**cfg))
        results[name] = val_phase(model, val_tensors)
        models[name] = model
    visualize(results, models["1. Attention + 位置埋め込み"], val_examples)

if __name__ == "__main__":
    main()
