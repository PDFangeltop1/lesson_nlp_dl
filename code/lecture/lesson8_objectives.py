"""第8回:事前学習の目的関数を比べる(GPT の次文字予測 vs BERT のマスク予測)、T5 のスパン破損の例
同じデータ(民法)・同じ大きさの Transformer を、
    CLM(Causal LM、GPT 型):因果マスクあり、全位置で次の文字を予測
    MLM(Masked LM、BERT 型):マスクなし(双方向)、15% の位置だけ元の文字を予測
で学習し、「穴埋め」と「続きの予測」の2つの課題で比べる。

実行方法:review_nlp_dl フォルダで(先に lesson7_prepare_data.py を実行しておく)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson8_objectives.py
実行時間:CPU で約5分
"""
from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lesson7_mini_gpt as g  # noqa: E402  データの読み込みだけ使う

# ==================== 設定 ====================
SEED = 0
BLOCK_SIZE = 64          # 系列の長さ
D_MODEL = 128            # 埋め込みの次元
NUM_HEADS = 4            # ヘッド数
NUM_LAYERS = 4           # ブロックの数
DROPOUT = 0.1            # ドロップアウト率
INIT_STD = 0.02          # 重みの初期化の標準偏差(第7回と同じ)
TRAIN_STEPS = 2000       # 学習ステップ数(両モデル同じ)
BATCH_SIZE = 32          # バッチサイズ
LEARNING_RATE = 1e-3     # 学習率
WARMUP_STEPS = 100       # ウォームアップ
LOG_INTERVAL = 500       # ログの間隔
MASK_RATE = 0.15         # MLM でマスクする割合(BERT と同じ)
MASK_TOKEN_RATE = 0.8    # 選んだ位置のうち [MASK] に置き換える割合
RANDOM_TOKEN_RATE = 0.1  # 選んだ位置のうちランダムな文字に置き換える割合(残り 0.1 はそのまま)
EVAL_BATCHES = 50        # 評価に使うバッチ数
DEMO_TEXT = "権利の濫用は、これを許さない。"   # 穴埋めの例(第1条3項)
DEMO_SPAN = (3, 5)       # 穴にする位置(「濫用」)
SPAN_TEXT = "私権の享有は、出生に始まる。"     # T5 の例(第3条1項)
SPAN_POSITIONS = [(3, 5), (7, 9)]             # T5 の例で消すスパン(「享有」「出生」)


# ==================== モデル ====================
class Block(nn.Module):
    """Pre-LN の Transformer ブロック(PyTorch の SDPA を使う。causal で因果マスクの有無を切り替える)。"""

    def __init__(self, causal: bool) -> None:
        super().__init__()
        self.causal = causal
        self.ln1, self.ln2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.proj = nn.Linear(D_MODEL, D_MODEL)
        self.ffn = nn.Sequential(nn.Linear(D_MODEL, 4 * D_MODEL), nn.GELU(), nn.Linear(4 * D_MODEL, D_MODEL))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d) → (B, T, d)"""
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, NUM_HEADS, -1).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal,
                                           dropout_p=DROPOUT if self.training else 0.0)
        x = x + self.drop(self.proj(o.transpose(1, 2).reshape(B, T, d)))
        return x + self.drop(self.ffn(self.ln2(x)))


class LM(nn.Module):
    """causal=True なら GPT 型(デコーダのみ)、False なら BERT 型(エンコーダのみ)。それ以外は同じ。"""

    def __init__(self, vocab_size: int, causal: bool) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab_size, D_MODEL)
        self.pos = nn.Embedding(BLOCK_SIZE, D_MODEL)
        self.blocks = nn.ModuleList([Block(causal) for _ in range(NUM_LAYERS)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        init_weights(self)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, T) → logits (B, T, V)"""
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def init_weights(model: nn.Module) -> None:
    """GPT-2 と同じ初期化:Linear・Embedding を標準偏差 INIT_STD の正規分布、バイアスを0にする。"""
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=INIT_STD)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)


# ==================== データ ====================
def windows(data: torch.Tensor, n: int) -> torch.Tensor:
    """ランダムな位置から長さ BLOCK_SIZE+1 の系列を n 本切り出す。"""
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (n,))
    return torch.stack([data[i:i + BLOCK_SIZE + 1] for i in ix])


def mlm_corrupt(x: torch.Tensor, mask_id: int, vocab_size: int):
    """BERT のマスク:15% の位置を選び、80% を [MASK]、10% をランダムな文字、10% をそのままにする。"""
    chosen = torch.rand(x.shape) < MASK_RATE
    r = torch.rand(x.shape)
    inp = x.clone()
    inp[chosen & (r < MASK_TOKEN_RATE)] = mask_id
    rand_pos = chosen & (r >= MASK_TOKEN_RATE) & (r < MASK_TOKEN_RATE + RANDOM_TOKEN_RATE)
    inp[rand_pos] = torch.randint(vocab_size - 1, (int(rand_pos.sum()),))  # [MASK] 以外の文字
    target = torch.where(chosen, x, torch.full_like(x, -100))              # -100 は損失を計算しない印
    return inp, target


def lr_at(step: int) -> float:
    """ウォームアップ → コサイン減衰の学習率。"""
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    p = (step - WARMUP_STEPS) / (TRAIN_STEPS - WARMUP_STEPS)
    return 0.1 * LEARNING_RATE + 0.45 * LEARNING_RATE * (1 + math.cos(math.pi * p))


# ==================== 各フェーズ ====================
def train_phase(kind: str, train: torch.Tensor, vocab_size: int) -> tuple[LM, list[int]]:
    """kind='CLM' または 'MLM' で学習する。1ステップで損失を計算した文字数も記録する。"""
    torch.manual_seed(SEED)
    model = LM(vocab_size, causal=(kind == "CLM"))
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.1)
    n_targets, t0 = [], time.time()
    for step in range(TRAIN_STEPS):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step)
        w = windows(train, BATCH_SIZE)
        if kind == "CLM":
            inp, target = w[:, :-1], w[:, 1:]                    # 1文字ずらし
        else:
            inp, target = mlm_corrupt(w[:, :-1], vocab_size - 1, vocab_size)
        loss = F.cross_entropy(model(inp).reshape(-1, vocab_size), target.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        n_targets.append(int((target != -100).sum()))
        if step % LOG_INTERVAL == 0 or step == TRAIN_STEPS - 1:
            print(f"[{kind}] step {step:5d}  loss {loss.item():.3f}  ({time.time() - t0:.0f}秒)")
    return model, n_targets


@torch.no_grad()
def val_phase(models: dict, val: torch.Tensor, mask_id: int) -> dict:
    """2つの課題で正解率を測る。
    穴埋め:15% の位置を [MASK] にし、その文字を当てる。CLM は左側(元の文字のまま)だけを使って当てる。
    続き:系列の最後の文字を当てる。MLM は最後を [MASK] にして当てる(右側の文脈はない)。
    """
    torch.manual_seed(SEED + 1)
    res = {k: {"fill": [0, 0], "next": [0, 0]} for k in models}
    for m in models.values():
        m.eval()
    for _ in range(EVAL_BATCHES):
        w = windows(val, BATCH_SIZE)[:, :-1]                     # (B, T)
        holes = torch.rand(w.shape) < MASK_RATE
        holes[:, 0] = False                                      # CLM は位置0を当てられないので除く
        masked = w.masked_fill(holes, mask_id)
        last_masked = w.clone()
        last_masked[:, -1] = mask_id
        for k, m in models.items():
            if k == "CLM":
                pred_all = m(w).argmax(-1)                       # 位置 t の出力 = 位置 t+1 の予測
                fill_pred = torch.zeros_like(w)
                fill_pred[:, 1:] = pred_all[:, :-1]
                next_pred = pred_all[:, -2]
            else:
                fill_pred = m(masked).argmax(-1)
                next_pred = m(last_masked).argmax(-1)[:, -1]
            res[k]["fill"][0] += int((fill_pred[holes] == w[holes]).sum())
            res[k]["fill"][1] += int(holes.sum())
            res[k]["next"][0] += int((next_pred == w[:, -1]).sum())
            res[k]["next"][1] += w.size(0)
    return res


@torch.no_grad()
def visualize(models: dict, res: dict, n_targets: dict, vocab: list[str]) -> None:
    """正解率の表、1ステップの学習信号の量、穴埋めの例、T5 の形式の例を表示する。"""
    print(f"\n{'モデル':<6} {'穴埋め正解率':>10} {'続きの正解率':>10} {'1ステップで損失を計算した文字数':>20}")
    for k in models:
        f, n = res[k]["fill"], res[k]["next"]
        print(f"{k:<6} {f[0] / f[1]:>12.1%} {n[0] / n[1]:>12.1%} {sum(n_targets[k]) / len(n_targets[k]):>20.0f}")

    stoi = {c: i for i, c in enumerate(vocab)}
    mask_id = len(vocab) - 1
    ids = torch.tensor([[stoi[c] for c in DEMO_TEXT]])
    a, b = DEMO_SPAN
    shown = DEMO_TEXT[:a] + "□" * (b - a) + DEMO_TEXT[b:]
    print(f"\n穴埋めの例: {shown}(正解「{DEMO_TEXT[a:b]}」)")
    masked = ids.clone()
    masked[0, a:b] = mask_id
    mlm_pred = models["MLM"](masked).argmax(-1)[0, a:b]
    print(f"  MLM(左右を見る): {''.join(vocab[i] for i in mlm_pred.tolist())}")
    clm_pred = models["CLM"](ids[:, :a]).argmax(-1)[0, -1]
    print(f"  CLM(左だけ見て1文字目): {vocab[clm_pred]}  ← 「{DEMO_TEXT[:a]}」の次を予測")

    print(f"\nT5 のスパン破損の形式(例:{SPAN_TEXT})")
    inp, tgt, last = "", "", 0
    for n, (s, e) in enumerate(SPAN_POSITIONS):
        inp += SPAN_TEXT[last:s] + f"<X{n}>"
        tgt += f"<X{n}>" + SPAN_TEXT[s:e]
        last = e
    inp += SPAN_TEXT[last:]
    tgt += f"<X{len(SPAN_POSITIONS)}>"
    print(f"  エンコーダへの入力: {inp}")
    print(f"  デコーダの出力   : {tgt}")


def main() -> None:
    """CLM と MLM を学習し、比べる。"""
    random.seed(SEED)
    train, val, vocab = g.build_data()
    vocab = vocab + ["[MASK]"]                    # 最後の ID を [MASK] にする
    V = len(vocab)
    models, n_targets = {}, {}
    #n_targets: どれぐらいのデータが学習されていたのか？
    for kind in ["CLM", "MLM"]:
        models[kind], n_targets[kind] = train_phase(kind, train, V)
    res = val_phase(models, val, V - 1)
    visualize(models, res, n_targets, vocab)


if __name__ == "__main__":
    main()
