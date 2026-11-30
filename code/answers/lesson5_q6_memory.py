"""第5回 応用6:長い判決文を入れたときの Attention のメモリを計算する
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson5_q6_memory.py
※ 計算だけなので train_phase / val_phase は省略し、compute_phase と visualize だけにしている。
"""
# ==================== 設定 ====================
SEQ_LEN     = 50_000   # 系列の長さ n(トークン数)
D_HEAD      = 128      # 1ヘッドの次元 d_k
NUM_HEADS   = 32       # ヘッド数
NUM_LAYERS  = 32       # 層の数
BYTES       = 2        # float16 は 2 バイト
KV          = 2        # K と V の2つ
GPU_MEMORY_GB = 80     # 比較用:GPU 1枚のメモリ(H100 80GB)
SEQ_LENS_TO_SHOW = [1_000, 8_000, 50_000, 200_000]  # 長さを変えて比べる
GB = 10 ** 9           # 1 GB(10^9 バイト)
GIB = 1024 ** 3        # 1 GiB(2^30 バイト)

# ==================== 計算 ====================
def score_bytes(n, per="all"):
    one = n * n * BYTES
    return one if per == "one" else one * NUM_HEADS * NUM_LAYERS

def kv_cache_bytes(n):
    return KV * NUM_LAYERS * NUM_HEADS * D_HEAD * n * BYTES

def compute_phase():
    return {n: (score_bytes(n, "one"), score_bytes(n), kv_cache_bytes(n)) for n in SEQ_LENS_TO_SHOW}

def visualize(r):
    one, total, kv = r[SEQ_LEN]
    print(f"n={SEQ_LEN:,}: 1層1ヘッドのスコア行列 {one/GB:.1f} GB、全{NUM_LAYERS}層×{NUM_HEADS}ヘッド {total/GB:,.0f} GB"
          f" = {total/GB/1000:.2f} TB ({total/GIB:,.0f} GiB)")
    print(f"GPU {GPU_MEMORY_GB}GB の {total/GB/GPU_MEMORY_GB:.0f} 枚分\n")
    print(f"{'n':>9} | {'スコア 1層1ヘッド':>16} | {'スコア 全体':>12} | {'KVキャッシュ':>12}")
    for n, (o, t, k) in r.items():
        print(f"{n:>9,} | {o/GB:13.3f} GB | {t/GB:9.1f} GB | {k/GB:9.2f} GB")

# ==================== 実行 ====================
def main():
    visualize(compute_phase())

if __name__ == "__main__":
    main()
