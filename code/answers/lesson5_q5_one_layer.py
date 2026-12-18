"""第5回 応用5:定義語タスクを Self-Attention 1層で解けるか(層の数を変えて比べる)
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson5_q5_one_layer.py
モデル・データ・学習は講義のコード(code/lecture/lesson5_self_attention.py)を import して使う。
"""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson5_self_attention as L5

# ==================== 設定 ====================
RUNS = [(1, 3e-3), (2, 3e-3), (3, 3e-3), (3, 1e-3)]   # 比べる (層の数, 学習率)
SPIKE_WINDOW = 500         # 最後の何ステップで損失の最大値を見るか(学習の崩壊を検出する)
L5.LOG_INTERVAL = 1000     # ログ間隔(講義のコードの設定を上書き)
SHOW_POSITION_FROM = -1    # 重みを表示する Query の位置(最後)

# ==================== 各フェーズ ====================
def train_phase(num_layers, lr):
    L5.NUM_LAYERS = num_layers          # Model() が参照する設定を上書き
    L5.LEARNING_RATE = lr
    torch.manual_seed(L5.SEED)
    return L5.train_phase(L5.Model(use_pos=True))

def val_phase(model, val_tensors):
    return L5.val_phase(model, val_tensors)

def visualize(results, model_1layer, val_examples):
    print(f"\n{'層の数':<6}{'学習率':>8}{'val_loss':>9}{'正解率':>9}{'最後の' + str(SPIKE_WINDOW) + 'stepの最大loss':>22}")
    for (n, lr), m in results.items():
        print(f"{n:<6}{lr:8.0e}{m['val_loss']:9.3f}{m['val_acc']:9.1%}{m['late_max_loss']:22.3g}")
    toks, ans = val_examples[0]
    x, _ = L5.to_tensor([(toks, ans)])
    with torch.no_grad():
        logits, weights = model_1layer(x)
    print(f"\n1層モデル  入力: {' '.join(toks)}  正解: {ans}  予測: {L5.VOCAB[logits.argmax(-1).item()]}")
    print("最後の位置の重み: " + "  ".join(f"{t}:{w:.2f}" for t, w in zip(toks, weights[0][0, SHOW_POSITION_FROM].tolist())))

# ==================== 実行 ====================
def main():
    val_tensors, val_examples = L5.build_data()
    results, models = {}, {}
    for n, lr in RUNS:
        print(f"[{n} 層、学習率 {lr:.0e}]")
        model, history = train_phase(n, lr)
        results[(n, lr)] = {**val_phase(model, val_tensors), "late_max_loss": max(history[-SPIKE_WINDOW:])}
        models[(n, lr)] = model
    visualize(results, models[RUNS[0]], val_examples)

if __name__ == "__main__":
    main()
