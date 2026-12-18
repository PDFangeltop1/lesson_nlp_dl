"""第8回 基礎1:4種類のモデルの Attention マスクを表示する
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q1_masks.py --config dir_lesson_nlp_dl/configs/lesson8_answers/q1/masks.yaml
結果は data/lesson8_answers_results/q1/<YAML の名前>/ に保存する。
"""
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第7回のファイルと同じログの形
SEE, HIDE = "■", "□"  # 見る/見ない(表示の記号。設定ではない)


# ==================== マスクを作る ====================
def bert_mask(n):
    """双方向:すべて見る"""
    return torch.ones(n, n, dtype=torch.bool)


def gpt_mask(n):
    """因果:自分と左だけ見る(下三角)"""
    return torch.tril(torch.ones(n, n, dtype=torch.bool))


def prefix_mask(n, p):
    """入力部分(先頭 p 列)は全員から見え、残りは因果"""
    m = gpt_mask(n)
    m[:, :p] = True
    return m


def cross_mask(n_dec, n_enc):
    """デコーダの各位置は、エンコーダの全位置を見る"""
    return torch.ones(n_dec, n_enc, dtype=torch.bool)


def show(title, m):
    """行=見る側(クエリ)、列=見られる側(キー)で表示する"""
    print(f"\n{title}")
    for row in m:
        print("  " + " ".join(SEE if v else HIDE for v in row))


# ==================== 確認 ====================
def check_phase(cfg):
    """各マスクの性質を確かめる"""
    n, p = cfg.seq_len, cfg.prefix_len
    assert bert_mask(n).all()
    assert not gpt_mask(n).triu(1).any()           # 右上(未来)は見ない
    pm = prefix_mask(n, p)
    assert pm[0, p - 1] and not pm[0, p]            # 入力の最初の位置は入力の最後を見るが、出力は見ない
    print("確認OK")


def visualize(cfg) -> dict:
    """マスクを表示し、{名前: マスク(0/1 のリスト)} を返す"""
    n, p = cfg.seq_len, cfg.prefix_len
    masks = {"(a) BERT": bert_mask(n), "(b) GPT": gpt_mask(n),
             f"(c) プレフィックス LM(入力{p}+出力{n - p})": prefix_mask(n, p),
             "(d-1) T5 エンコーダの自己注意": bert_mask(n), "(d-2) T5 デコーダの自己注意": gpt_mask(n),
             "(d-3) T5 クロスアテンション(行=デコーダ、列=エンコーダ)": cross_mask(n, n)}
    for title, m in masks.items():
        show(title, m)
    return {k: m.int().tolist() for k, m in masks.items()}


def main():
    """確認と表示を実行し、結果を保存する。"""
    cfg, run_dir = setup()
    check_phase(cfg)
    save_result(run_dir, visualize(cfg))


if __name__ == "__main__":
    main()
