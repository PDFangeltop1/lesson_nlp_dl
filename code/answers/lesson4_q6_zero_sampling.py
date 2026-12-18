"""第4回 問題6:0 を多く含む数(三千二百万五十一 など)の正解率を、sample() の変更で上げる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson4_q6_zero_sampling.py
モデル・符号化は講義のコード(code/lecture/lesson4_seq2seq_attention.py)をそのまま使う。
"""
import sys, random, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
from lesson4_seq2seq_attention import Seq2Seq, encode, decode, to_kanji, TV, PAD

# ==================== 設定 ====================
SEED          = 0      # 乱数のシード
TRAIN_STEPS   = 4001   # 学習の総ステップ数(講義と同じ)
LOG_INTERVAL  = 1000   # 何ステップごとに損失を表示するか
BATCH_SIZE    = 64     # ミニバッチのサイズ
LEARNING_RATE = 3e-3   # 学習率
GRAD_CLIP     = 1.0    # 勾配クリッピングの上限
MIN_DIGITS    = 1      # 生成する数の最小桁数
MAX_DIGITS    = 12     # 生成する数の最大桁数
ZERO_MIX      = 0.5    # 改良版:0 を多く含む数を混ぜる割合
P_ZERO        = 0.5    # 改良版:先頭以外の各桁を 0 にする確率
NUM_TEST      = 1000   # 各テストセットの件数
ZERO_THRESHOLD = 0.4   # 「0が多い数」とみなす、0 の桁の割合(先頭を除く)
EXAMPLES = ["三千二百万五十一", "八億六百万七千三", "四百十五", "七百九"]  # 表示する例

# ==================== データ ====================
def sample_uniform():
    """講義の sample():桁数を一様に選び、その桁数の数を一様に選ぶ"""
    k = random.randint(MIN_DIGITS, MAX_DIGITS)
    n = random.randint(10 ** (k - 1), 10 ** k - 1)
    return to_kanji(n), str(n)

def sample_zero_heavy():
    """先頭以外の各桁を確率 P_ZERO で 0 にする(「万」「億」の位が空くような数が出やすい)"""
    k = random.randint(MIN_DIGITS, MAX_DIGITS)
    digits = [str(random.randint(1, 9))]
    digits += ["0" if random.random() < P_ZERO else str(random.randint(1, 9)) for _ in range(k - 1)]
    n = int("".join(digits))
    return to_kanji(n), str(n)

def sample_mixed():
    """改良版の sample():一様な数と 0 の多い数を ZERO_MIX の割合で混ぜる"""
    return sample_zero_heavy() if random.random() < ZERO_MIX else sample_uniform()

def zero_ratio(t):
    return t[1:].count("0") / max(len(t) - 1, 1)

def build_data():
    """テストセット:通常の数と、0 の多い数"""
    random.seed(SEED + 1)    # 学習用とは別の乱数で作る
    normal = [sample_uniform() for _ in range(NUM_TEST)]
    zeros = []
    while len(zeros) < NUM_TEST:
        s = sample_zero_heavy()
        if len(s[1]) >= 5 and zero_ratio(s[1]) >= ZERO_THRESHOLD:
            zeros.append(s)
    return {"通常の数": normal, "0の多い数(5桁以上)": zeros}

# ==================== 各フェーズ ====================
def train_phase(model, sampler):
    """学習:sampler で作ったデータで学習する"""
    torch.manual_seed(SEED); random.seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history = []
    model.train()
    t0 = time.perf_counter()
    for step in range(TRAIN_STEPS):
        src, tgt = encode([sampler() for _ in range(BATCH_SIZE)])
        loss = F.cross_entropy(model(src, tgt).reshape(-1, TV), tgt[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP); opt.step()
        history.append(loss.item())
        if step % LOG_INTERVAL == 0:
            print(f"  step {step:5d}  loss {loss.item():.4f}")
    print(f"  学習時間 {time.perf_counter() - t0:.0f}秒")
    return model, history

def val_phase(model, test_sets):
    """評価:各テストセットの完全一致率"""
    model.eval()
    metrics = {}
    for name, data in test_sets.items():
        src, _ = encode(data)
        pred, _ = model.greedy(src)
        metrics[name] = sum(decode(p) == t for (_, t), p in zip(data, pred)) / len(data)
    return metrics

def visualize(all_metrics, models):
    """正解率の比較と、例の変換結果を表示する"""
    names = list(next(iter(all_metrics.values())).keys())
    print(f"\n{'学習データ':<12}" + "".join(f"{n:>22}" for n in names))
    for label, m in all_metrics.items():
        print(f"{label:<12}" + "".join(f"{m[n]:>22.1%}" for n in names))
    print()
    for kanji in EXAMPLES:
        src, _ = encode([(kanji, "0")])
        outs = "   ".join(f"{label}: {decode(model.greedy(src)[0][0])}" for label, model in models.items())
        print(f"{kanji:<10} → {outs}")

# ==================== 実行 ====================
def main():
    test_sets = build_data()
    samplers = {"一様(講義)": sample_uniform, "0多めを混ぜる": sample_mixed}
    all_metrics, models = {}, {}
    for label, sampler in samplers.items():
        print(f"[{label}]")
        torch.manual_seed(SEED)
        model, history = train_phase(Seq2Seq(use_attn=True), sampler)
        all_metrics[label] = val_phase(model, test_sets)
        models[label] = model
    visualize(all_metrics, models)

if __name__ == "__main__":
    main()
