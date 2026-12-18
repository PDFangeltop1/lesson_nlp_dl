"""第5回 導出4:W_Q = W_K と制約すると何が起きるか
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson5_q4_tied_qk.py
check_phase:ランダムな重みで、S の対称性、A の非対称性、「自分を見る」傾向を確かめる
train_phase / val_phase:講義の定義語タスク(双方向、位置埋め込みあり)を、W_Q=W_K と通常で比べる
"""
import math, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson5_self_attention as L5

# ==================== 設定 ====================
SEED      = 0      # 乱数のシード
SEQ_LEN   = 8      # check_phase の系列の長さ
D_MODEL   = 16     # check_phase の次元
NUM_TRIALS = 1000  # 「自分を最も強く見る」割合を測る試行回数
ATOL      = 1e-5   # 一致とみなす誤差
L5.TRAIN_STEPS = 2000   # 学習ステップ数(講義の 3000 より少し減らす)
L5.LOG_INTERVAL = 1000  # ログ間隔

# ==================== 理論の確認 ====================
def check_phase():
    torch.manual_seed(SEED)
    r = {}
    X = torch.randn(SEQ_LEN, D_MODEL)
    W = torch.randn(D_MODEL, D_MODEL) / math.sqrt(D_MODEL)
    S = (X @ W) @ (X @ W).T / math.sqrt(D_MODEL)
    A = S.softmax(-1)
    r["S 対称"] = torch.allclose(S, S.T, atol=ATOL)
    r["S の固有値の最小値(≥0 なら半正定値)"] = round(torch.linalg.eigvalsh(S).min().item(), 6)
    r["A 対称"] = torch.allclose(A, A.T, atol=ATOL)
    r["A[0,1] と A[1,0]"] = (round(A[0, 1].item(), 3), round(A[1, 0].item(), 3))
    # 自分を最も強く見る行の割合
    for name, tied in [("W_Q=W_K", True), ("別々", False)]:
        count = 0
        for _ in range(NUM_TRIALS):
            X = torch.randn(SEQ_LEN, D_MODEL)
            Wq = torch.randn(D_MODEL, D_MODEL) / math.sqrt(D_MODEL)
            Wk = Wq if tied else torch.randn(D_MODEL, D_MODEL) / math.sqrt(D_MODEL)
            S = (X @ Wq) @ (X @ Wk).T
            count += (S.argmax(-1) == torch.arange(SEQ_LEN)).float().mean().item()
        r[f"自分を最も強く見る行の割合({name})"] = f"{count / NUM_TRIALS:.1%}"
    return r

# ==================== 学習での比較 ====================
def tie_qk(model):
    """各層の W_K を W_Q と同じパラメータにする"""
    for layer in model.layers:
        layer.Wk = layer.Wq
    return model

def train_phase(tied):
    torch.manual_seed(L5.SEED)
    model = L5.Model(use_pos=True, causal=False)
    if tied:
        model = tie_qk(model)
    return L5.train_phase(model)

def val_phase(model, val_tensors):
    return L5.val_phase(model, val_tensors)

def visualize(check, results):
    print("[ランダムな重みでの確認]")
    for k, v in check.items():
        print(f"  {k}: {v}")
    print(f"\n[定義語タスク、双方向、{L5.TRAIN_STEPS} ステップ]")
    for name, m in results.items():
        print(f"  {name:<10} val_loss {m['val_loss']:.3f}  正解率 {m['val_acc']:.1%}")

# ==================== 実行 ====================
def main():
    check = check_phase()
    val_tensors, _ = L5.build_data()
    results = {}
    for name, tied in [("W_Q=W_K", True), ("別々", False)]:
        print(f"[{name}]")
        model, history = train_phase(tied)
        results[name] = val_phase(model, val_tensors)
    visualize(check, results)

if __name__ == "__main__":
    main()
