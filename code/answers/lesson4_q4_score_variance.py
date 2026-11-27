"""第4回 導出4:内積スコア q·k の分散は次元 d とともにどう増えるか
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson4_q4_score_variance.py
※ 学習するパラメータがないので train_phase は省略し、確認(check_phase)と表示(visualize)だけにしている。
"""
import torch

# ==================== 設定 ====================
SEED        = 0                       # 乱数のシード
DIMS        = [4, 16, 64, 256, 1024]  # 調べる次元 d
NUM_SAMPLES = 100000                  # 分散を測るための q,k の組の数
SEQ_LEN     = 8                       # softmax の飽和を見るときのキーの数

# ==================== 各フェーズ ====================
def check_phase():
    """各 d で q·k の分散と、softmax の最大重み・勾配の大きさを測る"""
    torch.manual_seed(SEED)
    rows = []
    for d in DIMS:
        q = torch.randn(NUM_SAMPLES, d)          # 各成分 平均0 分散1
        k = torch.randn(NUM_SAMPLES, d)
        score = (q * k).sum(-1)
        # softmax の飽和:1つのクエリと SEQ_LEN 個のキー
        s_raw = torch.randn(SEQ_LEN, d) @ torch.randn(d)
        stats = {}
        for name, s in [("raw", s_raw), ("scaled", s_raw / d ** 0.5)]:
            s = s.clone().requires_grad_(True)
            p = s.softmax(-1)
            p.max().backward()
            stats[name] = (p.max().item(), s.grad.abs().max().item())
        rows.append((d, score.var().item(), (score / d ** 0.5).var().item(), stats))
    return rows

def visualize(rows):
    """表で表示する"""
    print(f"{'d':>5} | {'Var(q·k)':>9} | {'Var(q·k/√d)':>11} | {'max α(そのまま)':>14} {'勾配':>8} | {'max α(√dで割る)':>14} {'勾配':>8}")
    for d, v, vs, st in rows:
        print(f"{d:>5} | {v:9.1f} | {vs:11.3f} | {st['raw'][0]:14.3f} {st['raw'][1]:8.1e} | {st['scaled'][0]:14.3f} {st['scaled'][1]:8.1e}")

# ==================== 実行 ====================
def main():
    rows = check_phase()
    visualize(rows)

if __name__ == "__main__":
    main()
