"""第10回 応用4:事前学習データを混ぜる設定で、SFT の例を見る回数をそろえて比べる。
混ぜる設定だけステップ数を増やして SFT のエポックをマスクあり(800)とそろえ、混合(800)と並べる。
実行方法:review_nlp_dl フォルダで。1 回に 1 つの設定を回し(同時に回してよい)、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10_q4_fair_mix.py --config dir_lesson_nlp_dl/configs/lesson10_answers/q4/1_mask800.yaml
    (2_mix0.5_800.yaml、3_mix0.5_1600.yaml も同じように回す)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10_q4_fair_mix.py     # まとめ
混ぜる割合やステップ数を変えるときは、YAML をコピーして setting.mix_rate と train.train_steps を書く
(エポックをそろえるステップ数 = 800 × 32 ÷ バッチ内の SFT の例数)。
結果は data/lesson10_answers_results/q4/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson10_sft as s  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.data import build_data  # noqa: E402
from common.cfg.minigpt import load_model  # noqa: E402
from common.cfg.legal_sft import build_sft_data, make_batches  # noqa: E402  第10回の部品

CONFIG_DIR = CONFIGS_DIR / "lesson10_answers/q4"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ
GROUPS = ["SFT学習", "SFT未使用", "未学習"]   # 表に出すグループ


def sft_epochs(cfg) -> float:
    """SFT の例を何エポック見たか(講義と同じく、事前学習の例数は四捨五入)。"""
    b = cfg.train.batch_size
    return (b - round(b * cfg.setting.mix_rate)) * cfg.train.train_steps / cfg.n_examples


def check_phase(cfg) -> dict:
    """この設定で学習・評価する。SFT 前のモデルの事前学習の検証損失も測る。"""
    torch.manual_seed(cfg.seed)
    base, vocab, _ = load_model(cfg, path_of(cfg.paths.models_dir) / cfg.model_path)
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, pre_val, _ = build_data(cfg)
    data = build_sft_data(cfg, LOG_FLAG=False)
    X, Y = make_batches(data["train"], stoi, cfg.setting.mask_prompt, cfg)
    t0 = time.time()
    model, hist = s.train_phase(base, X, Y, pre_train, cfg)
    res = s.val_phase(model, data, stoi, vocab, pre_val, cfg)
    print(f"[{cfg.name}] 学習と評価 {time.time() - t0:.0f}秒")
    base_loss = s.pretrain_val_loss(base, pre_val, cfg)
    print(f"\nSFT前の事前学習の検証損失: {base_loss:.3f}")
    for v in res.values():                     # 生成例は表に使わないので保存しない
        if isinstance(v, dict):
            v.pop("例", None)
    return {"name": cfg.name, "mix": cfg.setting.mix_rate, "steps": cfg.train.train_steps,
            "batch": cfg.train.batch_size, "n_examples": len(data["train"]), "res": res,
            "last_loss": hist[-1], "base_loss": base_loss}


def visualize(rows: list) -> None:
    """結果を表にして表示する。"""
    from common.config import Settings  # noqa: E402  エポックの計算に使う形にそろえる
    print(f"\n{'設定':<14}{'SFTエポック':>10}{'グループ':>10}{'A冒頭':>8}{'A完全':>8}{'B正解':>8}{'拒否':>8}")
    for row in rows:
        name, res = row["name"], row["res"]
        ep = sft_epochs(Settings({"train": {"batch_size": row["batch"], "train_steps": row["steps"]},
                                  "setting": {"mix_rate": row["mix"]}, "n_examples": row["n_examples"]}))
        for gname in GROUPS:
            r = res[gname]
            print(f"{name:<14}{ep:>10.1f}{gname:>10}{r['A 冒頭一致']:>8.0%}{r['A 完全一致']:>8.0%}"
                  f"{r['B 正解']:>8.0%}{r['拒否した']:>8.0%}")
        print(f"{'':<14}{'':>10}{'架空の条番号':>10}{'':>24}{res['架空の条番号']['拒否した']:>8.0%}")
        print(f"{'':<14}{'':>10}{'実在の第千条台':>10}{'':>24}{res['実在の第千条台']['拒否した']:>8.0%}"
              f"  ({res['実在の第千条台']['数']} 条)")
    print(f"\n{'設定':<14}{'事前学習の検証損失':>12}{'最後の学習損失':>12}")
    for row in rows:
        print(f"{row['name']:<14}{row['res']['事前学習の検証損失']:>12.3f}{row['last_loss']:>12.3f}")


def main() -> None:
    """--config があれば 1 つの設定で学習・評価して保存し、なければ保存した結果をまとめて表にする"""
    if "--config" not in sys.argv:
        rows = list(load_results(results_dir_of(CONFIG_DIR)).values())   # YAML の名前の順(1_mask800, 2_mix0.5_800, 3_mix0.5_1600)
        if rows:
            print(f"SFT前の事前学習の検証損失: {rows[0]['base_loss']:.3f}")
            visualize(rows)
        return
    cfg, run_dir = setup()
    print(f"[設定] {cfg.name}(割合 {cfg.setting.mix_rate}、{cfg.train.train_steps} ステップ)")
    row = check_phase(cfg)
    visualize([row])
    save_result(run_dir, row)


if __name__ == "__main__":
    main()
