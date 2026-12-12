"""第10回 応用4:事前学習データを混ぜる設定で、SFT の例を見る回数をそろえて比べる。
混ぜる設定だけステップ数を増やして SFT のエポックをマスクあり(800)とそろえ、混合(800)と並べる。
使い方:python lesson10_q4_fair_mix.py [混ぜる割合(既定 0.5)]"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "lecture"))
import lesson10_sft as s  # noqa: E402

# ==================== 設定 ====================
BASE_STEPS = s.SFT_STEPS        # 講義と同じステップ数(800)
DEFAULT_MIX = s.MIX_RATE        # 混ぜる割合の既定値(講義と同じ 0.5)
GROUPS = ["SFT学習", "SFT未使用", "未学習"]   # 表に出すグループ


def train_with_steps(base, X, Y, pre_train, mix: float, steps: int, name: str):
    """講義の train_phase を、ステップ数だけ変えて呼ぶ(学習率のスケジュールも steps に合わせて伸びる)。"""
    s.SFT_STEPS = steps
    try:
        return s.train_phase(base, X, Y, pre_train, mix, name)
    finally:
        s.SFT_STEPS = BASE_STEPS


def sft_epochs(mix: float, steps: int, n_examples: int) -> float:
    """SFT の例を何エポック見たか(講義と同じく、事前学習の例数は四捨五入)。"""
    return (s.SFT_BATCH - round(s.SFT_BATCH * mix)) * steps / n_examples


def make_settings(mix: float) -> list:
    """比べる3つの設定を作る。エポックをそろえるステップ数 = 800 × 32 ÷(バッチ内の SFT の例数)。"""
    n_sft = s.SFT_BATCH - round(s.SFT_BATCH * mix)
    long_steps = round(BASE_STEPS * s.SFT_BATCH / n_sft)
    return [                    # (表示名, 事前学習データを混ぜる割合, ステップ数)
        ("マスクあり 800", 0.0, BASE_STEPS),
        (f"混合{mix} {BASE_STEPS}", mix, BASE_STEPS),
        (f"混合{mix} {long_steps}", mix, long_steps),
    ]


def check_phase(settings: list) -> list:
    """3つの設定で学習・評価する。"""
    torch.manual_seed(s.SEED)
    base, vocab, _ = s.g.load_model()
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, pre_val, _ = s.g.build_data()
    data = s.build_sft_data(LOG_FLAG=False)
    X, Y = s.make_batches(data["train"], stoi, mask_prompt=True)
    rows = []
    for name, mix, steps in settings:
        t0 = time.time()
        model, hist = train_with_steps(base, X, Y, pre_train, mix, steps, name)
        res = s.val_phase(model, data, stoi, vocab, pre_val)
        rows.append((name, mix, steps, res, hist))
        print(f"[{name}] 学習と評価 {time.time() - t0:.0f}秒")
    print(f"\nSFT前の事前学習の検証損失: {s.pretrain_val_loss(base, pre_val):.3f}")
    return rows, len(data["train"])


def visualize(rows: list, n_examples: int) -> None:
    """結果を表にして表示する。"""
    print(f"\n{'設定':<14}{'SFTエポック':>10}{'グループ':>10}{'A冒頭':>8}{'A完全':>8}{'B正解':>8}{'拒否':>8}")
    for name, mix, steps, res, _ in rows:
        ep = sft_epochs(mix, steps, n_examples)
        for gname in GROUPS:
            r = res[gname]
            print(f"{name:<14}{ep:>10.1f}{gname:>10}{r['A 冒頭一致']:>8.0%}{r['A 完全一致']:>8.0%}"
                  f"{r['B 正解']:>8.0%}{r['拒否した']:>8.0%}")
        print(f"{'':<14}{'':>10}{'架空の条番号':>10}{'':>24}{res['架空の条番号']['拒否した']:>8.0%}")
        print(f"{'':<14}{'':>10}{'実在の第千条台':>10}{'':>24}{res['実在の第千条台']['拒否した']:>8.0%}"
              f"  ({res['実在の第千条台']['数']} 条)")
    print(f"\n{'設定':<14}{'事前学習の検証損失':>12}{'最後の学習損失':>12}")
    for name, _, _, res, hist in rows:
        print(f"{name:<14}{res['事前学習の検証損失']:>12.3f}{hist[-1]:>12.3f}")


def main() -> None:
    """比較を実行する。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("mix", nargs="?", type=float, default=DEFAULT_MIX, help="事前学習データを混ぜる割合")
    mix = ap.parse_args().mix
    settings = make_settings(mix)
    print(f"[設定] " + "、".join(f"{n}(割合 {m}、{st} ステップ)" for n, m, st in settings))
    rows, n = check_phase(settings)
    visualize(rows, n)


if __name__ == "__main__":
    main()
