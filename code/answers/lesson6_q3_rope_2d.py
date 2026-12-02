"""第6回 導出3:2次元の RoPE で (R_m q)^T (R_n k) = q^T R_{n-m} k を数値で確かめる
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson6_q3_rope_2d.py
3つの式で計算して一致するかを見る
  (1) 回転してから内積  (R_m q)·(R_n k)
  (2) q^T R_{n-m} k
  (3) 展開した式 (q·k) cos φ + (q2 k1 - q1 k2) sin φ,  φ = (n-m)θ
※ 学習しないので train_phase は省略し、check_phase と visualize だけにしている。
"""
import math, torch

# ==================== 設定 ====================
SEED   = 0                                  # 乱数のシード
THETA  = 0.3                                # 回転の角速度 θ
POS_PAIRS = [(0, 3), (5, 8), (10, 13), (4, 1), (7, 7)]   # (m, n) の組
ATOL   = 1e-6

# ==================== 計算 ====================
def R(pos):
    a = pos * THETA
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=torch.float64)

def check_phase():
    torch.manual_seed(SEED)
    q, k = torch.randn(2, dtype=torch.float64), torch.randn(2, dtype=torch.float64)
    rows = []
    for m, n in POS_PAIRS:
        phi = (n - m) * THETA
        s1 = (R(m) @ q) @ (R(n) @ k)
        s2 = q @ R(n - m) @ k
        s3 = (q @ k) * math.cos(phi) + (q[1] * k[0] - q[0] * k[1]) * math.sin(phi)
        rows.append((m, n, s1.item(), s2.item(), s3.item()))
    ok_matrix = all(torch.allclose(R(m).T @ R(n), R(n - m), atol=ATOL) for m, n in POS_PAIRS)
    return rows, ok_matrix, (q @ k).item()

def visualize(result):
    rows, ok_matrix, qk = result
    print(f"R_m^T R_n = R_(n-m) がすべての組で成り立つ: {ok_matrix}")
    print(f"{'m':>3}{'n':>3}{'n-m':>5} | {'(1)回転→内積':>12}{'(2)q^T R k':>12}{'(3)展開式':>12}")
    for m, n, s1, s2, s3 in rows:
        print(f"{m:>3}{n:>3}{n-m:>5} | {s1:12.6f}{s2:12.6f}{s3:12.6f}")
    print(f"(回転なしの q·k = {qk:.6f})")

# ==================== 実行 ====================
def main():
    visualize(check_phase())

if __name__ == "__main__":
    main()
