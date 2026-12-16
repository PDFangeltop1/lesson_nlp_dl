"""第7回:ミニGPT(文字単位)を一から実装し、民法の条文で学習する

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson7_prepare_data.py   # 先に1回だけ
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson7_mini_gpt.py

保存済みのモデルがあれば学習を飛ばして評価だけ行う(やり直すときは --retrain を付ける)。
"""
from __future__ import annotations

import json
import logging
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==================== 設定 ====================
SEED = 0                 # 乱数のシード
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"  # 学習したモデルの重み(Git に含めない)
TXT_PATH = DATA_DIR / "minpo.txt"          # lesson7_prepare_data.py で作ったテキスト
MODEL_PATH = MODELS_DIR / "lesson7" / "lesson7_mini_gpt.pt"  # 学習済みモデルの保存先
VAL_EVERY = 10           # 条文の10個に1個を検証用にする

# モデル
BLOCK_SIZE = 128         # 一度に見る文字数(文脈の長さ)
D_MODEL = 192            # 埋め込みの次元
NUM_HEADS = 6            # ヘッド数(1ヘッド 32 次元)
NUM_LAYERS = 4           # ブロックの数
FFN_MULT = 4             # FFN の中間層の倍率
DROPOUT = 0.1            # ドロップアウト率
INIT_STD = 0.02          # 重みの初期化の標準偏差(GPT-2 と同じ)

# 学習
TRAIN_STEPS = 3000       # 学習の総ステップ数
BATCH_SIZE = 32          # ミニバッチの系列数
MAX_LR = 1e-3            # 学習率の最大値
MIN_LR = 1e-4            # コサイン減衰の最後の学習率
WARMUP_STEPS = 200       # ウォームアップのステップ数
WEIGHT_DECAY = 0.1       # 重み減衰(2次元以上の重みだけにかける)
BETAS = (0.9, 0.95)      # AdamW のβ
GRAD_CLIP = 1.0          # 勾配ノルムの上限
LOG_INTERVAL = 250       # 何ステップごとにログを出すか
EVAL_BATCHES = 20        # 途中評価で使うバッチ数

# 生成
PROMPTS = ["第五百四十一条 ", "第七百九条 ", "第九百九十九条 "]  # 生成の書き出し
GEN_CHARS = 80           # 生成する文字数
TEMPERATURE = 0.8        # 温度
TOP_K = 20               # 上位何文字から選ぶか
BIGRAM_SMOOTHING = 0.01  # バイグラムの加算スムージング

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ==================== データ ====================
def build_data() -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """条文を読み、文字を ID にして、学習用・検証用のテンソルと語彙を返す。"""
    if not TXT_PATH.exists():
        sys.exit(f"{TXT_PATH} がありません。先に lesson7_prepare_data.py を実行してください。")
    lines = TXT_PATH.read_text(encoding="utf-8").splitlines()
    train_lines = [l for i, l in enumerate(lines) if i % VAL_EVERY != VAL_EVERY - 1]
    val_lines = [l for i, l in enumerate(lines) if i % VAL_EVERY == VAL_EVERY - 1]
    # 語彙は学習データから作る。検証データだけにある文字は <unk> にする
    vocab = ["<unk>"] + sorted(set("\n".join(train_lines) + "\n"))
    stoi = {c: i for i, c in enumerate(vocab)}
    encode = lambda ls: torch.tensor([stoi.get(c, 0) for c in "\n".join(ls) + "\n"])
    return encode(train_lines), encode(val_lines), vocab


def get_batch(data: torch.Tensor, batch_size: int = BATCH_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """ランダムな位置から長さ BLOCK_SIZE の入力と、1文字ずらした正解を切り出す。"""
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (batch_size,))
    x = torch.stack([data[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in ix])
    return x, y


# ==================== モデル ====================
class CausalSelfAttention(nn.Module):
    """因果マスク付きのマルチヘッド Self-Attention(第5・6回の式をそのまま書く)。"""

    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)   # Q,K,V をまとめて1回で計算
        self.proj = nn.Linear(D_MODEL, D_MODEL)      # W_O
        self.drop_attn = nn.Dropout(DROPOUT)
        self.drop_out = nn.Dropout(DROPOUT)
        mask = torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE, dtype=torch.bool))
        self.register_buffer("mask", mask)           # 学習しないが、モデルと一緒に保存・移動する

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d) → (B, T, d)"""
        B, T, d = x.shape
        h, dk = NUM_HEADS, d // NUM_HEADS
        q, k, v = self.qkv(x).split(d, dim=-1)                       # 各 (B, T, d)
        q, k, v = (t.view(B, T, h, dk).transpose(1, 2) for t in (q, k, v))  # (B, h, T, dk)
        s = q @ k.transpose(-2, -1) / math.sqrt(dk)                  # (B, h, T, T)
        s = s.masked_fill(~self.mask[:T, :T], float("-inf"))        # 未来を見ない
        a = self.drop_attn(F.softmax(s, dim=-1))
        o = (a @ v).transpose(1, 2).reshape(B, T, d)                 # ヘッドをつなぐ
        return self.drop_out(self.proj(o))


class FFN(nn.Module):
    """位置ごとの2層 MLP(GELU)。"""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(D_MODEL, FFN_MULT * D_MODEL)
        self.proj = nn.Linear(FFN_MULT * D_MODEL, D_MODEL)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d) → (B, T, d)"""
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LN の Transformer ブロック。"""

    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ffn = FFN()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """残差ストリームに Attention と FFN の出力を足していく。"""
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """文字単位の GPT:埋め込み → ブロック × L → LayerNorm → 出力層。"""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, D_MODEL)
        self.pos_emb = nn.Embedding(BLOCK_SIZE, D_MODEL)   # 学習型の位置埋め込み
        self.drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList([Block() for _ in range(NUM_LAYERS)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight             # 重み共有(weight tying)
        self.apply(self._init_weights)
        # 残差に足し込む出力層は、層の数に応じて小さく初期化する(GPT-2)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=INIT_STD / math.sqrt(2 * NUM_LAYERS))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        """Linear と Embedding を平均0・標準偏差 INIT_STD で初期化する。"""
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=INIT_STD)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B, T) の文字ID → ロジット (B, T, V) と(正解があれば)損失。"""
        B, T = idx.shape
        assert T <= BLOCK_SIZE, f"入力長 {T} が BLOCK_SIZE {BLOCK_SIZE} を超えています"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, n: int, temperature: float, top_k: int) -> torch.Tensor:
        """1文字ずつ予測して後ろにつなげる(自己回帰生成)。"""
        for _ in range(n):
            ctx = idx[:, -BLOCK_SIZE:]                    # 長すぎたら最後の BLOCK_SIZE 文字だけ
            logits, _ = self(ctx)
            logits = logits[:, -1] / temperature          # 最後の位置の予測だけ使う
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# ==================== 学習の部品 ====================
def lr_at(step: int) -> float:
    """ウォームアップ(線形)→ コサイン減衰の学習率。"""
    if step < WARMUP_STEPS:
        return MAX_LR * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, TRAIN_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def make_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    """2次元以上の重みだけに重み減衰をかける AdamW を作る(バイアス・LayerNorm は除く)。"""
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    decay = [p for p in params.values() if p.dim() >= 2]
    no_decay = [p for p in params.values() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": WEIGHT_DECAY},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=MAX_LR, betas=BETAS)


@torch.no_grad()
def estimate_loss(model: nn.Module, data: torch.Tensor) -> float:
    """ランダムな EVAL_BATCHES 個のバッチで平均損失を見積もる(途中経過用)。"""
    model.eval()
    losses = [model(*get_batch(data))[1].item() for _ in range(EVAL_BATCHES)]
    model.train()
    return sum(losses) / len(losses)


def save_model(model: nn.Module, vocab: list[str], history: dict) -> None:
    """重み・語彙・学習履歴を保存する。"""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)  # models/lessonN/ がなければ作る
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "history": history}, MODEL_PATH)
    log.info("保存しました: %s", MODEL_PATH)


def load_model() -> tuple[MiniGPT, list[str], dict]:
    """保存したモデルを読み込む。"""
    ckpt = torch.load(MODEL_PATH)
    model = MiniGPT(len(ckpt["vocab"]))
    model.load_state_dict(ckpt["state_dict"])
    log.info("読み込みました: %s", MODEL_PATH)
    return model, ckpt["vocab"], ckpt["history"]


# ==================== 各フェーズ ====================
def sanity_checks(model: MiniGPT, train: torch.Tensor, vocab_size: int) -> None:
    """学習前の確認:パラメータ数、初期損失 ≈ ln V、因果マスクで未来が漏れないこと。"""
    n = sum(p.numel() for p in model.parameters())
    print(f"パラメータ数: {n:,}(埋め込みと出力層は共有)")
    x, y = get_batch(train)
    model.eval()
    _, loss = model(x, y)
    print(f"初期損失: {loss.item():.3f}(一様分布なら ln V = ln {vocab_size} = {math.log(vocab_size):.3f})")
    # 位置 t より後ろの文字を変えても、位置 0..t の出力は変わらないはず
    t = BLOCK_SIZE // 2
    x2 = x.clone()
    x2[:, t + 1:] = torch.randint(vocab_size, x2[:, t + 1:].shape)
    l1, _ = model(x)
    l2, _ = model(x2)
    diff = (l1[:, :t + 1] - l2[:, :t + 1]).abs().max().item()
    print(f"未来の文字を変えたときの、位置0〜{t}の出力の最大の差: {diff:.2e}(0 なら漏れなし)")
    model.train()


def train_phase(model: MiniGPT, train: torch.Tensor, val: torch.Tensor) -> tuple[MiniGPT, dict]:
    """学習:ウォームアップ+コサイン減衰、勾配クリッピング付きの AdamW で学習する。"""
    opt = make_optimizer(model)
    history = {"step": [], "train": [], "val": [], "grad_norm": []}
    log.info("学習開始: %d ステップ", TRAIN_STEPS)
    t0 = time.time()
    for step in range(TRAIN_STEPS):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(train)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP).item()
        opt.step()
        if step % LOG_INTERVAL == 0 or step == TRAIN_STEPS - 1:
            tr, va = estimate_loss(model, train), estimate_loss(model, val)
            for k, v in zip(history, (step, tr, va, gnorm)):
                history[k].append(v)
            print(f"step {step:5d}  lr {lr_at(step):.2e}  train {tr:.3f}  val {va:.3f}  "
                  f"勾配ノルム {gnorm:.2f}  ({time.time() - t0:.0f}秒)")
    log.info("学習終了: %.0f 秒", time.time() - t0)
    return model, history


def bigram_val_loss(train: torch.Tensor, val: torch.Tensor, vocab_size: int) -> float:
    """比較用:加算スムージング付きの文字バイグラムの検証損失(nats/文字)。"""
    counts = torch.full((vocab_size, vocab_size), BIGRAM_SMOOTHING)
    pairs = Counter(zip(train[:-1].tolist(), train[1:].tolist()))
    for (a, b), c in pairs.items():
        counts[a, b] += c
    logp = (counts / counts.sum(1, keepdim=True)).log()
    return -logp[val[:-1], val[1:]].mean().item()


@torch.no_grad()
def val_phase(model: MiniGPT, train: torch.Tensor, val: torch.Tensor, vocab_size: int) -> dict:
    """評価:検証データ全体を BLOCK_SIZE ごとに区切って損失と PPL を計算し、バイグラムと比べる。"""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(val) - 1, BLOCK_SIZE):
        x = val[i:i + BLOCK_SIZE].unsqueeze(0)
        y = val[i + 1:i + BLOCK_SIZE + 1].unsqueeze(0)
        x = x[:, :y.size(1)]
        _, loss = model(x, y)
        total += loss.item() * y.numel()
        count += y.numel()
    gpt = total / count
    bigram = bigram_val_loss(train, val, vocab_size)
    print(f"\n検証データ全体({count:,} 文字)")
    print(f"  {'モデル':<10} {'損失(nats/文字)':>16} {'PPL':>8}")
    print(f"  {'一様分布':<10} {math.log(vocab_size):>16.3f} {vocab_size:>8.1f}")
    print(f"  {'バイグラム':<10} {bigram:>16.3f} {math.exp(bigram):>8.1f}")
    print(f"  {'ミニGPT':<10} {gpt:>16.3f} {math.exp(gpt):>8.1f}")
    return {"val_loss": gpt, "val_ppl": math.exp(gpt), "bigram_loss": bigram}


def visualize(model: MiniGPT, history: dict, vocab: list[str]) -> None:
    """損失の推移と、条番号を書き出しにした生成例を表示する。"""
    print("\n損失の推移")
    for s, tr, va in zip(history["step"], history["train"], history["val"]):
        print(f"  step {s:5d}  train {tr:.3f}  val {va:.3f}  差 {va - tr:+.3f}")
    stoi = {c: i for i, c in enumerate(vocab)}
    model.eval()
    torch.manual_seed(SEED)
    print(f"\n生成例(温度 {TEMPERATURE}、top-k {TOP_K})")
    for p in PROMPTS:
        idx = torch.tensor([[stoi.get(c, 0) for c in p]])
        #print("idx shape: {}".format(idx.shape))
        out = model.generate(idx, GEN_CHARS, TEMPERATURE, TOP_K)[0].tolist()
        #print("out shape: {}".format(len(out)))   
        text = "".join(vocab[i] for i in out).split("\n")[0]
        print(f"  {text}")
        
# ==================== 実行 ====================
def main() -> None:
    """データ準備 → 確認 → 学習(または読み込み)→ 評価 → 可視化。"""
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train, val, vocab = build_data()
    print(f"語彙数 {len(vocab)}、学習 {len(train):,} 文字、検証 {len(val):,} 文字")
    if MODEL_PATH.exists() and "--retrain" not in sys.argv:
        model, vocab, history = load_model()
    else:
        model = MiniGPT(len(vocab))
        sanity_checks(model, train, len(vocab))
        #print("train size: {}, val size: {}, vocab {}".format(train.shape, val.shape, len(vocab)))
        #sys.exit()
        model, history = train_phase(model, train, val)
        save_model(model, vocab, history)
    val_phase(model, train, val, len(vocab))
    visualize(model, history, vocab)


if __name__ == "__main__":
    main()
