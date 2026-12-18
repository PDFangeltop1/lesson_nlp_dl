"""第8回 応用5:早期終了を入れたとき、Llama 型は検証損失で GPT-2 型に勝つか
実行方法:review_nlp_dl フォルダで。1 回に 1 つの設定を回し、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q5_early_stop_llama.py --config dir_lesson_nlp_dl/configs/lesson8_answers/q5/1_gpt2.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q5_early_stop_llama.py --config dir_lesson_nlp_dl/configs/lesson8_answers/q5/2_llama.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q5_early_stop_llama.py     # まとめ
講義の lesson8_gpt2_vs_llama.py のモデル・データ・評価をそのまま使い、
学習の途中で検証損失を測って「最良の時点」を記録する。CPU で 1 つの設定あたり約7分。
結果は data/lesson8_answers_results/q5/<YAML の名前>/ に保存する。
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson8_gpt2_vs_llama as gl  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.data import build_data  # noqa: E402
from common.cfg.llama import GPT  # noqa: E402
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR  # noqa: E402
from common.results import load_results, save_result  # noqa: E402

CONFIG_DIR = CONFIGS_DIR / "lesson8_answers/q5"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ


# ==================== 各フェーズ ====================
def sanity_checks(cfg):
    """評価の間隔が総ステップ数を割り切るかを確かめる"""
    assert cfg.train.train_steps % cfg.eval_interval == 0
    print(f"[確認] 設定 {cfg.name}、{cfg.train.train_steps} ステップ、{cfg.eval_interval} ごとに検証")


def train_phase(train, val, V, cfg):
    """講義と同じ学習ループ。途中で検証損失を測り、履歴を返す"""
    tr, name = cfg.train, cfg.name
    torch.manual_seed(cfg.seed)
    model = GPT(V, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tr.max_lr, betas=tuple(tr.betas), weight_decay=tr.weight_decay)
    history, t0 = [], time.time()
    for step in range(1, tr.train_steps + 1):
        for grp in opt.param_groups:
            grp["lr"] = gl.lr_at(step - 1, cfg)
        model.train()
        x, y = gl.batch(train, cfg)
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
        opt.step()
        if step % cfg.eval_interval == 0:
            rng = torch.get_rng_state()          # 検証で乱数を使っても学習の乱数が変わらないようにする
            v = gl.val_phase(model, val, V, cfg)
            torch.set_rng_state(rng)
            history.append((step, v))
            print(f"[{name}] step {step:5d}  val {v:.3f}  ({time.time() - t0:.0f}秒)")
    return history


def val_phase(histories):
    """最良の時点と最後の時点の検証損失をまとめる"""
    return {k: (min(h, key=lambda r: r[1]), h[-1]) for k, h in histories.items()}


def visualize(histories, summary):
    """step ごとの検証損失の表と、最良・最後の検証損失の表を表示する"""
    print(f"\n{'step':>6}" + "".join(f"{k:>12}" for k in histories))
    for i in range(len(next(iter(histories.values())))):
        step = next(iter(histories.values()))[i][0]
        print(f"{step:>6}" + "".join(f"{h[i][1]:>12.3f}" for h in histories.values()))
    print(f"\n{'モデル':<10}{'最良の検証損失':>14}{'(step)':>8}{'最後の検証損失':>14}")
    for k, ((bs, bv), (_, lv)) in summary.items():
        print(f"{k:<10}{bv:>14.3f}{bs:>8}{lv:>14.3f}")


def main():
    """--config があれば 1 つの設定で学習して保存し、なければ保存した結果をまとめて表にする"""
    if "--config" not in sys.argv:
        results = load_results(results_dir_of(CONFIG_DIR))     # YAML の名前の順(1_gpt2, 2_llama)
        if results:
            histories = {r["name"]: [tuple(x) for x in r["history"]] for r in results.values()}
            visualize(histories, val_phase(histories))
        return
    cfg, run_dir = setup()
    train, val, vocab = build_data(cfg)
    V = len(vocab)
    sanity_checks(cfg)
    histories = {cfg.name: train_phase(train, val, V, cfg)}
    visualize(histories, val_phase(histories))
    save_result(run_dir, {"name": cfg.name, "history": histories[cfg.name]})


if __name__ == "__main__":
    main()
