"""第8回 応用4:学習信号の量を揃えて MLM と CLM を比べる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q4_fair_mlm.py
講義の lesson8_objectives.py のモデル・学習ループ・評価をそのまま使い、
「ステップ数」と「マスクの割合」だけを変える。CPU で約25分。
"""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lecture"))
import lesson8_objectives as ob  # noqa: E402

# ==================== 設定 ====================
BASE_STEPS = 2000         # 講義と同じステップ数
BASE_MASK = 0.15          # 講義と同じマスクの割合(評価もこの割合で行う)
STEP_FACTOR = 6.7         # 実験1で CLM が1ステップに使った文字数 ÷ MLM の文字数(2048/307)
HIGH_MASK = 0.40          # マスクの割合を増やす実験の値
SANITY_STEPS = 20         # 時間の見積もりに使うステップ数
RUNS = {                  # 名前: (学習ステップ数, 学習時のマスクの割合)
    "CLM(講義と同じ)": (BASE_STEPS, BASE_MASK),
    "MLM 15%(講義と同じ)": (BASE_STEPS, BASE_MASK),
    "MLM 40%": (BASE_STEPS, HIGH_MASK),
    "MLM 15% ×6.7ステップ": (round(BASE_STEPS * STEP_FACTOR), BASE_MASK),
}

# ==================== 各フェーズ ====================
def sanity_checks(train, V):
    """短い学習で時間を測り、全体の時間を見積もる(2.5節 確認13)"""
    ob.TRAIN_STEPS, ob.MASK_RATE = SANITY_STEPS, BASE_MASK
    t0 = time.time()
    ob.train_phase("MLM", train, V)
    per_step = (time.time() - t0) / SANITY_STEPS
    total = sum(s for s, _ in RUNS.values())
    print(f"[確認] 1ステップ {per_step:.3f} 秒 → 全体の見積もり {per_step * total / 60:.0f} 分")

def train_phase(train, V):
    """設定ごとに学習し、損失を計算した文字数の合計も記録する"""
    models, n_total = {}, {}
    for name, (steps, rate) in RUNS.items():
        ob.TRAIN_STEPS, ob.MASK_RATE = steps, rate
        kind = "CLM" if name.startswith("CLM") else "MLM"
        models[name], n = ob.train_phase(kind, train, V)
        n_total[name] = sum(n)
    ob.MASK_RATE = BASE_MASK        # 評価は全モデル同じ条件(15% の穴)で行う
    return models, n_total

def val_phase(models, val, V):
    """講義と同じ評価(穴埋め・続き)。CLM の名前は講義の関数に合わせて "CLM" にする"""
    renamed = {("CLM" if k.startswith("CLM") else k): m for k, m in models.items()}
    return ob.val_phase(renamed, val, V - 1)

def visualize(res, n_total):
    print(f"\n{'設定':<22}{'穴埋め':>8}{'続き':>8}{'学習した文字数の合計':>14}")
    for (k, r), n in zip(res.items(), n_total.values()):
        f, x = r["fill"][0] / r["fill"][1], r["next"][0] / r["next"][1]
        print(f"{k:<22}{f:>8.1%}{x:>8.1%}{n:>14,}")

def main():
    random.seed(ob.SEED)
    train, val, vocab = ob.g.build_data()
    V = len(vocab) + 1                  # 最後の ID を [MASK] にする(講義と同じ)
    sanity_checks(train, V)
    models, n_total = train_phase(train, V)
    res = val_phase(models, val, V)
    visualize(res, n_total)

if __name__ == "__main__":
    main()
