"""第9回 基礎3:KV キャッシュの大きさを計算し、小さいモデルで実際のテンソルの大きさと照らし合わせる。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson9_q3_kv_cache_size.py --config dir_lesson_nlp_dl/configs/lesson9_answers/q3/llama_32k.yaml
結果は data/lesson9_answers_results/q3/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402

GIB = 1024 ** 3         # 1 GiB のバイト数(単位なので設定ではない)


def kv_bytes(layers: int, d: int, heads: int, kv_heads: int, seq: int, bpv: int) -> int:
    """KV キャッシュのバイト数 = 2(K と V)× 層 × トークン × KV の次元 × バイト数。"""
    d_kv = d // heads * kv_heads          # KV の次元(ヘッドの次元 × KV ヘッド数)
    return 2 * layers * seq * d_kv * bpv


def check_phase(cfg) -> None:
    """小さい設定で、実際に K と V のテンソルを作り、バイト数が式と一致するかを確かめる。"""
    s, BYTES_PER_VALUE = cfg.small.to_dict(), cfg.bytes_per_value
    head_dim = s["d"] // s["heads"]
    cache = [torch.zeros(1, s["kv_heads"], s["seq"], head_dim, dtype=torch.float16)
             for _ in range(2 * s["layers"])]            # 層ごとに K と V
    real = sum(t.numel() * t.element_size() for t in cache)
    calc = kv_bytes(s["layers"], s["d"], s["heads"], s["kv_heads"], s["seq"], BYTES_PER_VALUE)
    assert real == calc, (real, calc)
    print(f"[確認] OK:小さい設定で、実テンソル {real} バイト = 式 {calc} バイト")


def visualize(cfg) -> dict:
    """(a)(b)(c) の答えを表にする。ビットのまま掛けた誤りも並べる。"""
    N_LAYERS, D_MODEL, N_HEADS, N_KV_HEADS_GQA = cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_kv_heads_gqa
    SEQ_LEN, BYTES_PER_VALUE, NUM_DOCS = cfg.seq_len, cfg.bytes_per_value, cfg.num_docs
    a = kv_bytes(N_LAYERS, D_MODEL, N_HEADS, N_HEADS, SEQ_LEN, BYTES_PER_VALUE)
    b = kv_bytes(N_LAYERS, D_MODEL, N_HEADS, N_KV_HEADS_GQA, SEQ_LEN, BYTES_PER_VALUE)
    print(f"(a) MHA 1系列          : {a / GIB:7.2f} GiB")
    print(f"(b) GQA 1系列          : {b / GIB:7.2f} GiB")
    print(f"(c) MHA {NUM_DOCS}件           : {a * NUM_DOCS / GIB:7.2f} GiB")
    print(f"(c) GQA {NUM_DOCS}件           : {b * NUM_DOCS / GIB:7.2f} GiB")
    print(f"誤り:16(ビット)を掛けた: {a / BYTES_PER_VALUE * 16 / GIB:7.2f} GiB(8倍大きい)")
    return {"mha_bytes": a, "gqa_bytes": b, "num_docs": NUM_DOCS}


def main() -> None:
    """YAML の大きさで確認し、KV キャッシュの大きさを表にして保存する"""
    cfg, run_dir = setup()
    check_phase(cfg)
    save_result(run_dir, visualize(cfg))


if __name__ == "__main__":
    main()
