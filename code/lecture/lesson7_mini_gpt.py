"""第7回:ミニGPT(文字単位)を一から実装し、民法の条文で学習する

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson7_prepare_data.py   # 先に1回だけ
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson7_mini_gpt.py --config dir_lesson_nlp_dl/configs/lesson7/mini_gpt.yaml

設定はすべて YAML に書く(コードには設定を書かない)。結果は data/lesson7_results/<YAML の名前>/ に保存する。
保存済みのモデルがあれば学習を飛ばして評価だけ行う(やり直すときは --retrain を付ける)。
同じ YAML で回し直すときは --overwrite を付ける(一度回した YAML は書き換えない。条件を変えるときは別の YAML を作る)。
"""
from __future__ import annotations

import logging
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
# 第7回で作った部品は common/cfg/ にある(設定は YAML から受け取る):
#   モデル(CausalSelfAttention, FFN, Block, MiniGPT)と保存・読み込み → common/cfg/minigpt.py
#   データ(build_data, get_batch) → common/cfg/data.py
#   学習の部品(lr_at, make_optimizer, estimate_loss) → common/cfg/train.py
#   パス → YAML の paths(講義のフォルダからの相対パス。common/paths.py の path_of で絶対パスにする)
from common.cfg.data import build_data, get_batch  # noqa: E402
from common.cfg.minigpt import MiniGPT, load_model, save_model  # noqa: E402
from common.cfg.train import estimate_loss, lr_at, make_optimizer  # noqa: E402
from common.config import setup  # noqa: E402
from common.paths import path_of  # noqa: E402
from common.results import save_result  # noqa: E402


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ==================== 各フェーズ ====================
def sanity_checks(model: MiniGPT, train: torch.Tensor, vocab_size: int, cfg) -> None:
    """学習前の確認:パラメータ数、初期損失 ≈ ln V、因果マスクで未来が漏れないこと。"""
    n = sum(p.numel() for p in model.parameters())
    print(f"パラメータ数: {n:,}(埋め込みと出力層は共有)")
    x, y = get_batch(train, cfg)
    model.eval()
    _, loss = model(x, y)
    print(f"初期損失: {loss.item():.3f}(一様分布なら ln V = ln {vocab_size} = {math.log(vocab_size):.3f})")
    # 位置 t より後ろの文字を変えても、位置 0..t の出力は変わらないはず
    t = cfg.model.block_size // 2
    x2 = x.clone()
    x2[:, t + 1:] = torch.randint(vocab_size, x2[:, t + 1:].shape)
    l1, _ = model(x)
    l2, _ = model(x2)
    diff = (l1[:, :t + 1] - l2[:, :t + 1]).abs().max().item()
    print(f"未来の文字を変えたときの、位置0〜{t}の出力の最大の差: {diff:.2e}(0 なら漏れなし)")
    model.train()


def train_phase(model: MiniGPT, train: torch.Tensor, val: torch.Tensor, cfg) -> tuple[MiniGPT, dict]:
    """学習:ウォームアップ+コサイン減衰、勾配クリッピング付きの AdamW で学習する。"""
    opt = make_optimizer(model, cfg)
    steps, every = cfg.train.train_steps, cfg.log_interval
    history = {"step": [], "train": [], "val": [], "grad_norm": []}
    log.info("学習開始: %d ステップ", steps)
    t0 = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y = get_batch(train, cfg)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip).item()
        opt.step()
        if step % every == 0 or step == steps - 1:
            tr, va = estimate_loss(model, train, cfg), estimate_loss(model, val, cfg)
            for k, v in zip(history, (step, tr, va, gnorm)):
                history[k].append(v)
            print(f"step {step:5d}  lr {lr_at(step, cfg):.2e}  train {tr:.3f}  val {va:.3f}  "
                  f"勾配ノルム {gnorm:.2f}  ({time.time() - t0:.0f}秒)")
    log.info("学習終了: %.0f 秒", time.time() - t0)
    return model, history


def bigram_val_loss(train: torch.Tensor, val: torch.Tensor, vocab_size: int, smoothing: float) -> float:
    """比較用:加算スムージング付きの文字バイグラムの検証損失(nats/文字)。"""
    counts = torch.full((vocab_size, vocab_size), smoothing)
    pairs = Counter(zip(train[:-1].tolist(), train[1:].tolist()))
    for (a, b), c in pairs.items():
        counts[a, b] += c
    logp = (counts / counts.sum(1, keepdim=True)).log()
    return -logp[val[:-1], val[1:]].mean().item()


@torch.no_grad()
def val_phase(model: MiniGPT, train: torch.Tensor, val: torch.Tensor, vocab_size: int, cfg) -> dict:
    """評価:検証データ全体を block_size ごとに区切って損失と PPL を計算し、バイグラムと比べる。"""
    model.eval()
    total, count = 0.0, 0
    T = cfg.model.block_size
    for i in range(0, len(val) - 1, T):
        x = val[i:i + T].unsqueeze(0)
        y = val[i + 1:i + T + 1].unsqueeze(0)
        x = x[:, :y.size(1)]
        _, loss = model(x, y)
        total += loss.item() * y.numel()
        count += y.numel()
    gpt = total / count
    bigram = bigram_val_loss(train, val, vocab_size, cfg.bigram_smoothing)
    print(f"\n検証データ全体({count:,} 文字)")
    print(f"  {'モデル':<10} {'損失(nats/文字)':>16} {'PPL':>8}")
    print(f"  {'一様分布':<10} {math.log(vocab_size):>16.3f} {vocab_size:>8.1f}")
    print(f"  {'バイグラム':<10} {bigram:>16.3f} {math.exp(bigram):>8.1f}")
    print(f"  {'ミニGPT':<10} {gpt:>16.3f} {math.exp(gpt):>8.1f}")
    return {"val_loss": gpt, "val_ppl": math.exp(gpt), "bigram_loss": bigram}


def visualize(model: MiniGPT, history: dict, vocab: list[str], cfg) -> list[str]:
    """損失の推移と、条番号を書き出しにした生成例を表示する。"""
    print("\n損失の推移")
    for s, tr, va in zip(history["step"], history["train"], history["val"]):
        print(f"  step {s:5d}  train {tr:.3f}  val {va:.3f}  差 {va - tr:+.3f}")
    stoi = {c: i for i, c in enumerate(vocab)}
    model.eval()
    g = cfg.generation
    torch.manual_seed(cfg.seed)
    print(f"\n生成例(温度 {g.temperature}、top-k {g.top_k})")
    samples = []
    for p in g.prompts:
        idx = torch.tensor([[stoi.get(c, 0) for c in p]])
        #print("idx shape: {}".format(idx.shape))
        out = model.generate(idx, g.gen_chars, g.temperature, g.top_k)[0].tolist()
        #print("out shape: {}".format(len(out)))   
        text = "".join(vocab[i] for i in out).split("\n")[0]
        print(f"  {text}")
        samples.append(text)
    return samples
        
# ==================== 実行 ====================
def main() -> None:
    """データ準備 → 確認 → 学習(または読み込み)→ 評価 → 可視化 → 結果の保存。"""
    cfg, run_dir = setup()
    model_path = path_of(cfg.paths.models_dir) / cfg.model_path
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train, val, vocab = build_data(cfg)
    print(f"語彙数 {len(vocab)}、学習 {len(train):,} 文字、検証 {len(val):,} 文字")
    if model_path.exists() and "--retrain" not in sys.argv:
        model, vocab, history = load_model(cfg, model_path)
    else:
        model = MiniGPT(len(vocab), cfg)
        sanity_checks(model, train, len(vocab), cfg)
        model, history = train_phase(model, train, val, cfg)
        save_model(model, vocab, history, model_path)
    metrics = val_phase(model, train, val, len(vocab), cfg)
    samples = visualize(model, history, vocab, cfg)
    save_result(run_dir, {"history": history, **metrics, "samples": samples, "model_path": str(model_path)})


if __name__ == "__main__":
    main()
