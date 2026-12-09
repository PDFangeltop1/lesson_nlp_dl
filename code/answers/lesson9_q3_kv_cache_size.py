"""第9回 基礎3:KV キャッシュの大きさを計算し、小さいモデルで実際のテンソルの大きさと照らし合わせる。"""
from __future__ import annotations

import torch

N_LAYERS = 32           # 層の数
D_MODEL = 4096          # 隠れ次元 d
N_HEADS = 32            # クエリのヘッド数
N_KV_HEADS_GQA = 8      # GQA の KV ヘッド数
SEQ_LEN = 32_000        # 文脈のトークン数
BYTES_PER_VALUE = 2     # 16ビット = 2バイト(ビット数のまま掛けない)
NUM_DOCS = 10           # 同時に処理する判決文の数
GIB = 1024 ** 3         # 1 GiB のバイト数
SMALL = dict(layers=2, d=64, heads=4, kv_heads=2, seq=10)   # 実テンソルで確かめる小さい設定


def kv_bytes(layers: int, d: int, heads: int, kv_heads: int, seq: int, bpv: int) -> int:
    """KV キャッシュのバイト数 = 2(K と V)× 層 × トークン × KV の次元 × バイト数。"""
    d_kv = d // heads * kv_heads          # KV の次元(ヘッドの次元 × KV ヘッド数)
    return 2 * layers * seq * d_kv * bpv


def check_phase() -> None:
    """小さい設定で、実際に K と V のテンソルを作り、バイト数が式と一致するかを確かめる。"""
    s = SMALL
    head_dim = s["d"] // s["heads"]
    cache = [torch.zeros(1, s["kv_heads"], s["seq"], head_dim, dtype=torch.float16)
             for _ in range(2 * s["layers"])]            # 層ごとに K と V
    real = sum(t.numel() * t.element_size() for t in cache)
    calc = kv_bytes(s["layers"], s["d"], s["heads"], s["kv_heads"], s["seq"], BYTES_PER_VALUE)
    assert real == calc, (real, calc)
    print(f"[確認] OK:小さい設定で、実テンソル {real} バイト = 式 {calc} バイト")


def visualize() -> None:
    """(a)(b)(c) の答えを表にする。ビットのまま掛けた誤りも並べる。"""
    a = kv_bytes(N_LAYERS, D_MODEL, N_HEADS, N_HEADS, SEQ_LEN, BYTES_PER_VALUE)
    b = kv_bytes(N_LAYERS, D_MODEL, N_HEADS, N_KV_HEADS_GQA, SEQ_LEN, BYTES_PER_VALUE)
    print(f"(a) MHA 1系列          : {a / GIB:7.2f} GiB")
    print(f"(b) GQA 1系列          : {b / GIB:7.2f} GiB")
    print(f"(c) MHA {NUM_DOCS}件           : {a * NUM_DOCS / GIB:7.2f} GiB")
    print(f"(c) GQA {NUM_DOCS}件           : {b * NUM_DOCS / GIB:7.2f} GiB")
    print(f"誤り:16(ビット)を掛けた: {a / BYTES_PER_VALUE * 16 / GIB:7.2f} GiB(8倍大きい)")


def main() -> None:
    check_phase()
    visualize()


if __name__ == "__main__":
    main()
