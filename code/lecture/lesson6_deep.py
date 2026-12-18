"""第6回 実験3:深いモデル(12層)で、LayerNorm の有無と位置を比べる
lesson6_transformer_block.py のモデルを使い、層の数だけ増やす。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson6_deep.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson6_transformer_block as T6
L5 = T6.L5

# ==================== 設定 ====================
DEEP_LAYERS   = 12      # 層の数
TRAIN_STEPS   = 1500    # 学習ステップ数(時間短縮のため減らす)
SEED          = 0       # 乱数のシード
KINDS         = ["B", "C", "D"]   # LNなし / Post-LN / Pre-LN
EARLY_WINDOW  = 300     # 最初の何ステップの損失の平均を見るか(学習の立ち上がり)
T6.NUM_LAYERS = DEEP_LAYERS
L5.TRAIN_STEPS = TRAIN_STEPS

# ==================== 各フェーズ ====================
def train_phase(kind):
    return T6.train_phase(kind, SEED)

def val_phase(model, val_tensors, history):
    m = T6.val_phase(model, val_tensors, history)
    m["early_mean"] = sum(history[:EARLY_WINDOW]) / EARLY_WINDOW
    m["final"] = history[-1]
    return m

def visualize(results):
    names = {"B": "B. LNなし", "C": "C. Post-LN", "D": "D. Pre-LN"}
    print(f"\n{DEEP_LAYERS}層、{TRAIN_STEPS}ステップ、学習率 {T6.LEARNING_RATE}")
    print(f"{'モデル':<14}{'正解率':>8}{'最初'+str(EARLY_WINDOW)+'stepの平均loss':>22}{'最後の'+str(T6.SPIKE_WINDOW)+'stepの最大loss':>24}")
    for k, m in results.items():
        print(f"{names[k]:<14}{m['val_acc']:8.1%}{m['early_mean']:22.3f}{m['late_max']:24.3g}")

# ==================== 実行 ====================
def main():
    val_tensors, _ = L5.build_data()
    results = {}
    for k in KINDS:
        print(f"[{k}]", end=" ", flush=True)
        model, history = train_phase(k)
        results[k] = val_phase(model, val_tensors, history)
    visualize(results)

if __name__ == "__main__":
    main()
