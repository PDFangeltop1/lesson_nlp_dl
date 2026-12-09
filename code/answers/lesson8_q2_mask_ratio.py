"""第8回 基礎2:選んだ位置を「すべて [MASK]」にした MLM と、BERT の 80/10/10 の MLM を比べる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q2_mask_ratio.py
講義の lesson8_objectives.py のモデル・学習ループをそのまま使い、置き換えの割合だけを変える。
"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lecture"))
import lesson8_objectives as ob  # noqa: E402

# ==================== 設定 ====================
TRAIN_STEPS = 2000     # 各モデルの学習ステップ数(講義と同じ)
EVAL_BATCHES = 30      # 評価に使うバッチ数
EVAL_RATE = 0.15       # 評価で書き換える位置の割合
SETTINGS = {           # 名前: ([MASK] にする割合, ランダムにする割合)。残りはそのまま
    "全部[MASK]": (1.0, 0.0),
    "80/10/10": (0.8, 0.1),
}

# ==================== 確認・学習 ====================
def sanity_checks(train, V):
    """置き換えの割合が設定どおりになっているかを数えて確かめる"""
    torch.manual_seed(ob.SEED)
    w = ob.windows(train, ob.BATCH_SIZE)[:, :-1]
    for name, (m, r) in SETTINGS.items():
        ob.MASK_TOKEN_RATE, ob.RANDOM_TOKEN_RATE = m, r
        inp, tgt = ob.mlm_corrupt(w, V - 1, V)
        chosen = tgt != -100
        n = int(chosen.sum())
        n_mask = int((inp[chosen] == V - 1).sum())
        n_same = int((inp[chosen] == w[chosen]).sum())
        print(f"[確認] {name}: 選んだ {n/w.numel():.1%}  [MASK] {n_mask/n:.1%}  "
              f"そのまま {n_same/n:.1%}(期待値 {m:.0%} / {1-m-r:.0%}、ランダムが偶然同じ文字になる分を除く)")

def train_phase(train, V):
    """設定ごとに MLM を学習する"""
    ob.TRAIN_STEPS = TRAIN_STEPS
    models = {}
    for name, (m, r) in SETTINGS.items():
        ob.MASK_TOKEN_RATE, ob.RANDOM_TOKEN_RATE = m, r
        models[name], _ = ob.train_phase("MLM", train, V)
    return models

@torch.no_grad()
def val_phase(models, val, V):
    """3種類の入力で「元の文字を当てられるか」を測る
    1. [MASK] の位置:穴埋め(事前学習と同じ状況)
    2. 書き換えのない本物の文字の位置:ファインチューニングで来る入力(そこの文字を出力できるか)
    3. ランダムな文字に書き換えた位置:入力をうのみにせず、元の文字を直せるか
    """
    torch.manual_seed(ob.SEED + 1)
    res = {k: {"mask": [0, 0], "real": [0, 0], "rand": [0, 0]} for k in models}
    for m in models.values():
        m.eval()
    for _ in range(EVAL_BATCHES):
        w = ob.windows(val, ob.BATCH_SIZE)[:, :-1]
        pos = torch.rand(w.shape) < EVAL_RATE
        masked = w.masked_fill(pos, V - 1)
        rnd = w.clone()
        rnd[pos] = torch.randint(V - 1, (int(pos.sum()),))
        changed = pos & (rnd != w)
        for k, m in models.items():
            for key, inp, where in [("mask", masked, pos), ("real", w, pos), ("rand", rnd, changed)]:
                pred = m(inp).argmax(-1)
                res[k][key][0] += int((pred[where] == w[where]).sum())
                res[k][key][1] += int(where.sum())
    return res

def visualize(res):
    print(f"\n{'設定':<12}{'[MASK]の穴埋め':>14}{'本物の文字':>12}{'ランダムを修正':>14}")
    for k, r in res.items():
        a = {key: c / n for key, (c, n) in r.items()}
        print(f"{k:<12}{a['mask']:>14.1%}{a['real']:>12.1%}{a['rand']:>14.1%}")

def main():
    random.seed(ob.SEED)
    train, val, vocab = ob.g.build_data()
    V = len(vocab) + 1                       # 最後の ID を [MASK] にする(講義と同じ)
    sanity_checks(train, V)
    models = train_phase(train, V)
    res = val_phase(models, val, V)
    visualize(res)

if __name__ == "__main__":
    main()
