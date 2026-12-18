"""第6回 応用5:Pre-LN から最後の LayerNorm(ln_f)を取り除くとどうなるか
講義の lesson6_transformer_block.py / lesson6_deep.py と同じ条件で、ln_f あり・なしを比べる。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson6_q5_no_final_ln.py
"""
import sys, torch, torch.nn as nn
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson6_transformer_block as T6
L5 = T6.L5

# ==================== 設定 ====================
RUNS = [  # (層の数, 学習ステップ数, シード)
    (3, 3000, 0), (3, 3000, 1), (3, 3000, 2),
    (12, 1500, 0),
]
EARLY_WINDOW = 300   # 最初の何ステップの平均損失を見るか

# ==================== 各フェーズ ====================
def train_phase(num_layers, steps, seed, final_ln):
    T6.NUM_LAYERS, L5.TRAIN_STEPS, L5.SEED = num_layers, steps, seed
    torch.manual_seed(seed)
    model = T6.GPTLike("pre")
    if not final_ln:
        model.ln_f = nn.Identity()          # 最後の LayerNorm を取り除く
    return L5.train_phase(model)

def val_phase(model, val_tensors, history):
    m = T6.val_phase(model, val_tensors, history)
    m["early"] = sum(history[:EARLY_WINDOW]) / EARLY_WINDOW
    with torch.no_grad():                   # 出力層に入る直前のベクトルの大きさ
        x, _ = val_tensors
        h = model.tok(x) + model.pos(torch.arange(x.size(1)))
        for b in model.blocks:
            h, _ = b(h)
        m["resid_norm"] = h[:, -1].norm(dim=-1).mean().item()
    return m

def visualize(rows):
    print(f"\n{'層':>3}{'seed':>5}{'ln_f':>6}{'正解率':>9}{'最初'+str(EARLY_WINDOW)+'平均loss':>16}{'最後500最大loss':>16}{'最終層の出力ノルム':>16}")
    for (n, steps, seed, fl), m in rows:
        print(f"{n:>3}{seed:>5}{'あり' if fl else 'なし':>6}{m['val_acc']:9.1%}{m['early']:16.3f}{m['late_max']:16.3g}{m['resid_norm']:16.1f}")

# ==================== 実行 ====================
def main():
    val_tensors, _ = L5.build_data()
    rows = []
    for n, steps, seed in RUNS:
        for fl in [True, False]:
            print(f"[{n}層 seed{seed} ln_f={'あり' if fl else 'なし'}]", end=" ", flush=True)
            model, hist = train_phase(n, steps, seed, fl)
            rows.append(((n, steps, seed, fl), val_phase(model, val_tensors, hist)))
    visualize(rows)

if __name__ == "__main__":
    main()
