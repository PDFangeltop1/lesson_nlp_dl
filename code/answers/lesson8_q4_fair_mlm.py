"""第8回 応用4:学習信号の量を揃えて MLM と CLM を比べる
実行方法:review_nlp_dl フォルダで。1 回に 1 つの設定を回し、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q4_fair_mlm.py --config dir_lesson_nlp_dl/configs/lesson8_answers/q4/1_clm.yaml
    (2_mlm15.yaml、3_mlm40.yaml、4_mlm15_x6.7.yaml も同じように回す)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q4_fair_mlm.py     # まとめ
講義の lesson8_objectives.py のモデル・学習ループ・評価をそのまま使い、
「ステップ数」と「マスクの割合」だけを変える(評価はどれも 15% の穴)。CPU で全部で約25分。
結果は data/lesson8_answers_results/q4/<YAML の名前>/ に保存する。
"""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson8_objectives as ob  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.data import build_data  # noqa: E402
from common.config import Settings, results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR  # noqa: E402
from common.results import load_results, save_result  # noqa: E402

CONFIG_DIR = CONFIGS_DIR / "lesson8_answers/q4"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ


# ==================== 各フェーズ ====================
def sanity_checks(train, V, cfg):
    """短い学習で時間を測り、この設定の時間を見積もる(2.5節 確認13)"""
    short = cfg.to_dict()
    short["train"]["train_steps"] = cfg.sanity_steps          # 見積もり用に、ステップ数だけ短くした設定
    t0 = time.time()
    ob.train_phase(cfg.kind, train, V, Settings(short))
    per_step = (time.time() - t0) / cfg.sanity_steps
    print(f"[確認] 1ステップ {per_step:.3f} 秒 → この設定の見積もり {per_step * cfg.train.train_steps / 60:.0f} 分")


def visualize(rows):
    """設定ごとの穴埋め・続きの正解率と、学習した文字数の合計を表にする"""
    print(f"\n{'設定':<22}{'穴埋め':>8}{'続き':>8}{'学習した文字数の合計':>14}")
    for r in rows:
        f, x = r["fill"][0] / r["fill"][1], r["next"][0] / r["next"][1]
        print(f"{r['name']:<22}{f:>8.1%}{x:>8.1%}{r['n_total']:>14,}")


def main():
    """--config があれば 1 つの設定で学習・評価して保存し、なければ保存した結果をまとめて表にする"""
    if "--config" not in sys.argv:
        results = load_results(results_dir_of(CONFIG_DIR))     # YAML の名前の順(1_clm, 2_mlm15, 3_mlm40, 4_mlm15_x6.7)
        if results:
            visualize(list(results.values()))
        return
    cfg, run_dir = setup()
    random.seed(cfg.seed)
    train, val, vocab = build_data(cfg)
    V = len(vocab) + 1                  # 最後の ID を [MASK] にする(講義と同じ)
    sanity_checks(train, V, cfg)
    model, n = ob.train_phase(cfg.kind, train, V, cfg)
    key = "CLM" if cfg.kind == "CLM" else cfg.name      # 講義の評価は "CLM" という名前で CLM と判断する
    res = ob.val_phase({key: model}, val, V - 1, cfg)[key]
    row = {"name": cfg.name, **res, "n_total": sum(n)}
    visualize([row])
    save_result(run_dir, row)


if __name__ == "__main__":
    main()
