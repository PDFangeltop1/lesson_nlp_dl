"""第8回 基礎2:選んだ位置を「すべて [MASK]」にした MLM と、BERT の 80/10/10 の MLM を比べる
実行方法:review_nlp_dl フォルダで。1 回に 1 つの設定を回し、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q2_mask_ratio.py --config dir_lesson_nlp_dl/configs/lesson8_answers/q2/1_all_mask.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q2_mask_ratio.py --config dir_lesson_nlp_dl/configs/lesson8_answers/q2/2_bert_801010.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q2_mask_ratio.py     # まとめ
講義の lesson8_objectives.py のモデル・学習ループをそのまま使い、置き換えの割合だけを変える(YAML の mlm)。
結果は data/lesson8_answers_results/q2/<YAML の名前>/ に保存する。
"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson8_objectives as ob  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.data import build_data  # noqa: E402
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR  # noqa: E402
from common.results import load_results, save_result  # noqa: E402

CONFIG_DIR = CONFIGS_DIR / "lesson8_answers/q2"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ


# ==================== 確認・学習 ====================
def sanity_checks(train, V, cfg):
    """置き換えの割合が設定どおりになっているかを数えて確かめる"""
    torch.manual_seed(cfg.seed)
    w = ob.windows(train, cfg.data.batch_size, cfg)[:, :-1]
    m, r = cfg.mlm.mask_token_rate, cfg.mlm.random_token_rate
    inp, tgt = ob.mlm_corrupt(w, V - 1, V, cfg)
    chosen = tgt != ob.IGNORE
    n = int(chosen.sum())
    n_mask = int((inp[chosen] == V - 1).sum())
    n_same = int((inp[chosen] == w[chosen]).sum())
    print(f"[確認] {cfg.name}: 選んだ {n/w.numel():.1%}  [MASK] {n_mask/n:.1%}  "
          f"そのまま {n_same/n:.1%}(期待値 {m:.0%} / {1-m-r:.0%}、ランダムが偶然同じ文字になる分を除く)")


@torch.no_grad()
def val_phase(model, val, V, cfg):
    """3種類の入力で「元の文字を当てられるか」を測る
    1. [MASK] の位置:穴埋め(事前学習と同じ状況)
    2. 書き換えのない本物の文字の位置:ファインチューニングで来る入力(そこの文字を出力できるか)
    3. ランダムな文字に書き換えた位置:入力をうのみにせず、元の文字を直せるか
    モデルは乱数を使わないので、設定ごとに別に測っても、どの設定も同じ位置で測る。
    """
    torch.manual_seed(cfg.seed + 1)
    res = {"mask": [0, 0], "real": [0, 0], "rand": [0, 0]}
    model.eval()
    for _ in range(cfg.eval.batches):
        w = ob.windows(val, cfg.data.batch_size, cfg)[:, :-1]
        pos = torch.rand(w.shape) < cfg.eval.hole_rate
        masked = w.masked_fill(pos, V - 1)
        rnd = w.clone()
        rnd[pos] = torch.randint(V - 1, (int(pos.sum()),))
        changed = pos & (rnd != w)
        for key, inp, where in [("mask", masked, pos), ("real", w, pos), ("rand", rnd, changed)]:
            pred = model(inp).argmax(-1)
            res[key][0] += int((pred[where] == w[where]).sum())
            res[key][1] += int(where.sum())
    return res


def visualize(res):
    """{設定の名前: 結果} を表にする"""
    print(f"\n{'設定':<12}{'[MASK]の穴埋め':>14}{'本物の文字':>12}{'ランダムを修正':>14}")
    for k, r in res.items():
        a = {key: c / n for key, (c, n) in r.items()}
        print(f"{k:<12}{a['mask']:>14.1%}{a['real']:>12.1%}{a['rand']:>14.1%}")


def main():
    """--config があれば 1 つの設定で学習・評価して保存し、なければ保存した結果をまとめて表にする"""
    if "--config" not in sys.argv:
        results = load_results(results_dir_of(CONFIG_DIR))     # YAML の名前の順(1_all_mask, 2_bert_801010)
        if results:
            visualize({r["name"]: r["res"] for r in results.values()})
        return
    cfg, run_dir = setup()
    random.seed(cfg.seed)
    train, val, vocab = build_data(cfg)
    V = len(vocab) + 1                       # 最後の ID を [MASK] にする(講義と同じ)
    sanity_checks(train, V, cfg)
    model, _ = ob.train_phase("MLM", train, V, cfg)
    res = val_phase(model, val, V, cfg)
    visualize({cfg.name: res})
    save_result(run_dir, {"name": cfg.name, "res": res})


if __name__ == "__main__":
    main()
