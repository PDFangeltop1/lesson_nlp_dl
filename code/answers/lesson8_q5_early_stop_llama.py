"""第8回 応用5:早期終了を入れたとき、Llama 型は検証損失で GPT-2 型に勝つか
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q5_early_stop_llama.py
講義の lesson8_gpt2_vs_llama.py のモデル・データ・評価をそのまま使い、
学習の途中で検証損失を測って「最良の時点」を記録する。CPU で約15分。
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lecture"))
import lesson8_gpt2_vs_llama as gl  # noqa: E402

# ==================== 設定 ====================
EVAL_INTERVAL = 250                 # 何ステップごとに検証損失を測るか
COMPARE = ["GPT-2 型", "Llama 型"]  # 比べる設定(講義の VARIANTS の名前)
CLIP_NORM = 1.0                     # 勾配クリッピング(講義と同じ)

# ==================== 各フェーズ ====================
def sanity_checks():
    """比べる名前が講義の設定にあるか、評価の間隔が総ステップ数を割り切るかを確かめる"""
    for name in COMPARE:
        assert name in gl.VARIANTS, name
    assert gl.TRAIN_STEPS % EVAL_INTERVAL == 0
    print(f"[確認] 設定 {COMPARE}、{gl.TRAIN_STEPS} ステップ、{EVAL_INTERVAL} ごとに検証")

def train_phase(name, train, val, V):
    """講義と同じ学習ループ。途中で検証損失を測り、履歴を返す"""
    torch.manual_seed(gl.SEED)
    model = gl.GPT(V, *gl.VARIANTS[name])
    opt = torch.optim.AdamW(model.parameters(), lr=gl.LEARNING_RATE, betas=(0.9, 0.95), weight_decay=0.1)
    history, t0 = [], time.time()
    for step in range(1, gl.TRAIN_STEPS + 1):
        for grp in opt.param_groups:
            grp["lr"] = gl.lr_at(step - 1)
        model.train()
        x, y = gl.batch(train)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        opt.step()
        if step % EVAL_INTERVAL == 0:
            rng = torch.get_rng_state()          # 検証で乱数を使っても学習の乱数が変わらないようにする
            v = gl.val_phase(model, val, V)
            torch.set_rng_state(rng)
            history.append((step, v))
            print(f"[{name}] step {step:5d}  val {v:.3f}  ({time.time() - t0:.0f}秒)")
    return history

def val_phase(histories):
    """最良の時点と最後の時点の検証損失をまとめる"""
    return {k: (min(h, key=lambda r: r[1]), h[-1]) for k, h in histories.items()}

def visualize(histories, summary):
    print(f"\n{'step':>6}" + "".join(f"{k:>12}" for k in histories))
    for i in range(len(next(iter(histories.values())))):
        step = next(iter(histories.values()))[i][0]
        print(f"{step:>6}" + "".join(f"{h[i][1]:>12.3f}" for h in histories.values()))
    print(f"\n{'モデル':<10}{'最良の検証損失':>14}{'(step)':>8}{'最後の検証損失':>14}")
    for k, ((bs, bv), (_, lv)) in summary.items():
        print(f"{k:<10}{bv:>14.3f}{bs:>8}{lv:>14.3f}")

def main():
    train, val, vocab = gl.g.build_data()
    V = len(vocab)
    sanity_checks()
    histories = {name: train_phase(name, train, val, V) for name in COMPARE}
    visualize(histories, val_phase(histories))

if __name__ == "__main__":
    main()
