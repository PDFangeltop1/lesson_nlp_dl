"""第9回:生成とデコーディング(greedy、ビームサーチ、温度、top-k、top-p、繰り返しペナルティ、KV キャッシュ)

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson9_decoding.py --config dir_lesson_nlp_dl/configs/lesson9/decoding.yaml
設定はすべて YAML(configs/lesson9/decoding.yaml)に書く。
第7回で学習・保存したミニGPT(models/lesson7/lesson7_mini_gpt.pt)を読み込んで使う。学習はしない。
結果は data/lesson9_results/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import path_of  # noqa: E402
from common.config import setup  # noqa: E402
from common.results import save_result  # noqa: E402
from common.cfg.minigpt import load_model  # noqa: E402
# 第9回で作った部品は common/cfg/decoding.py にあります:
#   KV キャッシュつきの順伝播、次の 1 文字の選び方(top-k・top-p・繰り返しペナルティ)、生成(generate・ビームサーチ)、評価の指標
from common.cfg.decoding import forward_cached, top_k_filter, top_p_filter, generate, beam_search, repeat_rate, distinct, match_rate, avg_logprob  # noqa: E402

GIB = 1024 ** 3             # 1 GiB のバイト数(単位なので設定ではない)


def method_spec(cfg, name: str) -> dict:
    """YAML の methods から、名前の方法の生成の設定を辞書で返す"""
    return cfg.methods.to_dict()[name]


@torch.no_grad()
def generate_no_cache(model, prompt: torch.Tensor, n: int) -> torch.Tensor:
    """比較用:毎回、全体を最初から計算し直す greedy。"""
    #seq shape: batch_size*文の長さ
    
    seq = prompt
    for _ in range(n):
        logits, _ = model(seq)
        seq = torch.cat([seq, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return seq[:, prompt.size(1):]


# ==================== データ ====================
def load_articles(cfg) -> dict[str, list[tuple[str, str]]]:
    """条文を (書き出し, 続きの正解) に分ける。学習用・検証用から cfg.articles.num_articles 個ずつ等間隔に選ぶ。"""
    a = cfg.articles
    VAL_EVERY, NUM_ARTICLES = a.val_every, a.num_articles
    PROMPT_BODY_CHARS, TARGET_CHARS = a.prompt_body_chars, a.target_chars
    lines = path_of(cfg.paths.law_txt).read_text(encoding="utf-8").splitlines()
    split = {
        "学習": [l for i, l in enumerate(lines) if i % VAL_EVERY != VAL_EVERY - 1],
        "検証": [l for i, l in enumerate(lines) if i % VAL_EVERY == VAL_EVERY - 1],
    }
    out = {}
    for name, ls in split.items():
        ls = [l for l in ls if len(l.split(" ", 1)[-1]) >= PROMPT_BODY_CHARS + TARGET_CHARS]

        #l.split(" ", 1):半角スペースを区切り文字として最大1回だけ文字列を分割する
        #len(l.split(" ", 1)[-1]) >= PROMPT_BODY_CHARS + TARGET_CHARS:
        step = len(ls) // NUM_ARTICLES
        picked = ls[::step][:NUM_ARTICLES]
        
        out[name] = []
        for l in picked:
            head, body = l.split(" ", 1)
            out[name].append((head + " " + body[:PROMPT_BODY_CHARS], body[PROMPT_BODY_CHARS:]))
    return out


# ==================== 確認 ====================
def check_phase(model, stoi, articles, cfg) -> None:
    """KV キャッシュが正しいか、フィルタが正しいかを、生成の前に確かめる。"""
    CACHE_TOL, TOP_K, TOP_P = cfg.check.cache_tol, cfg.check.top_k, cfg.check.top_p
    torch.manual_seed(cfg.seed)
    # (1) KV キャッシュ:書き出しを分けて処理しても、全体を一度に処理したロジットと一致する
    p = torch.tensor([[stoi.get(c, 0) for c in articles["検証"][0][0] + articles["検証"][0][1][:20]]])
    full, _ = model(p)
    half = p.size(1) // 2
    l1, cache = forward_cached(model, p[:, :half], None)
    rest = [l1]
    for t in range(half, p.size(1)):                             # 残りは1文字ずつ
        lt, cache = forward_cached(model, p[:, t:t + 1], cache)
        rest.append(lt)
    diff = (torch.cat(rest, 1) - full).abs().max().item()
    print(f"[確認1] KV キャッシュありとなしのロジットの差 {diff:.2e}(期待値 {CACHE_TOL:.0e} 以下)")
    assert diff < CACHE_TOL
    # (2) greedy の出力が、キャッシュの有無で同じ
    a = generate(model, p[:, :half], method_spec(cfg, "greedy"), 30, None)[0]
    b = generate_no_cache(model, p[:, :half], 30)[0].tolist()
    print(f"[確認2] greedy の30文字がキャッシュの有無で一致: {a == b}(期待値 True)")
    assert a == b
    # (3) top-p:残した確率の合計は p 以上で、最後の1つを除くと p 未満
    logits = model(p)[0][0, -1]
    kept = top_p_filter(logits, TOP_P) > float("-inf")
    probs = F.softmax(logits, -1)
    mass = probs[kept].sum().item()
    without_last = mass - probs[kept].min().item()
    print(f"[確認3] top-p {TOP_P}: 残した {int(kept.sum())} 文字の確率の合計 {mass:.3f}、"
          f"最小の1つを除くと {without_last:.3f}(期待値 ≥{TOP_P} と <{TOP_P})")
    assert mass >= TOP_P > without_last
    # (4) top-k:残るのはちょうど k 個(同点がない限り)
    n_k = int((top_k_filter(logits, TOP_K) > float("-inf")).sum())
    print(f"[確認4] top-k {TOP_K}: 残した文字数 {n_k}(期待値 {TOP_K})")
    assert n_k == TOP_K


# ==================== 可視化・実験 ====================
@torch.no_grad()
def show_distribution(model, stoi, itos, cfg) -> None:
    """実験1:次の1文字の分布が、温度でどう変わるか。"""
    DIST_PROMPT, TEMPS_TO_SHOW, TOP_TO_SHOW = cfg.distribution.prompt, cfg.distribution.temperatures, cfg.distribution.top_to_show
    p = torch.tensor([[stoi.get(c, 0) for c in DIST_PROMPT]])
    logits = model(p)[0][0, -1]
    print(f"\n=== 実験1:「{DIST_PROMPT}」の次の1文字の確率 ===")
    order = logits.argsort(descending=True)[:TOP_TO_SHOW]
    print("文字   " + "".join(f"温度{t:<6}" for t in TEMPS_TO_SHOW))
    probs = {t: F.softmax(logits / t, -1) for t in TEMPS_TO_SHOW}
    for i in order.tolist():
        print(f" {itos[i]}    " + "".join(f"{probs[t][i].item():>8.3f}  " for t in TEMPS_TO_SHOW))
    for t in TEMPS_TO_SHOW:
        pr = probs[t]
        ent = -(pr * pr.clamp_min(1e-12).log()).sum().item()
        print(f"温度 {t}: エントロピー {ent:.2f} nats(有効な候補数 e^H ≈ {math.exp(ent):.1f})")


@torch.no_grad()
def show_nucleus_sizes(model, stoi, articles, itos, cfg) -> None:
    """実験2:top-p で残る文字数は、位置によってどれだけ変わるか(top-k は常に k 個)。
    あわせて、候補が多く残る位置の例を、直前の文脈・正解・上位の候補と一緒に表示する。"""
    n = cfg.nucleus
    WIDE_NUCLEUS, NUM_WIDE_EXAMPLES, WIDE_CONTEXT_CHARS, WIDE_TOP_CANDS = n.wide, n.num_examples, n.context_chars, n.top_cands
    TOP_K, TOP_P, BLOCK_SIZE = cfg.check.top_k, cfg.check.top_p, cfg.model.block_size
    sizes = []
    wide_examples = []                                   # 候補が多い位置の例(表示用)
    for prompt, truth in articles["検証"]:
        text = (prompt + truth)[:BLOCK_SIZE]
        ids = torch.tensor([[stoi.get(c, 0) for c in text]])
        logits = model(ids)[0][0]                        # (文字数, 語彙数)。logits[j] は text[j+1] の予測
        probs = F.softmax(logits, dim=-1)
        kept = top_p_filter(logits, TOP_P) > float("-inf")   # (文字数, 語彙数)。残る候補なら True
        counts = kept.sum(-1).tolist()                   # counts[j]:位置 j で残る候補の数
        sizes += counts
        for j, m in enumerate(counts):
            if m < WIDE_NUCLEUS or j + 1 >= len(text) or len(wide_examples) >= NUM_WIDE_EXAMPLES:
                continue
            p, idx = probs[j].masked_fill(~kept[j], 0.0).sort(descending=True)   # 残った候補を確率の高い順に
            wide_examples.append({
                "pos": j, "num": m,
                "context": text[max(0, j + 1 - WIDE_CONTEXT_CHARS):j + 1],   # 位置 j までを含む直前の文字
                "answer": text[j + 1],
                "answer_p": probs[j, stoi.get(text[j + 1], 0)].item(),
                "cands": [(itos[i], q) for i, q in zip(idx[:WIDE_TOP_CANDS].tolist(), p[:WIDE_TOP_CANDS].tolist())],
            })

    sizes = torch.tensor(sizes, dtype=torch.float)
    print(f"\n=== 実験2:top-p {TOP_P} で残る文字数(検証の条文 {len(articles['検証'])} 個、{len(sizes)} 位置)===")
    for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
        print(f"  {int(q * 100):>3}% 点: {sizes.quantile(q).item():.0f} 文字")
    print(f"  1文字だけ残る位置: {(sizes == 1).float().mean().item():.0%}、"
          f"{TOP_K} 文字より多く残る位置: {(sizes > TOP_K).float().mean().item():.0%}")

    print(f"\n  候補が {WIDE_NUCLEUS} 個以上残る位置の例(最初の {NUM_WIDE_EXAMPLES} 件):")
    for ex in wide_examples:
        cands = " ".join(f"{c}:{q:.3f}" for c, q in ex["cands"])
        print(f"  位置{ex['pos']:>3} 候補{ex['num']:>4}個 文脈「…{ex['context']}」"
              f" 正解「{ex['answer']}」(確率 {ex['answer_p']:.3f})")
        print(f"      上位 {WIDE_TOP_CANDS} 候補: {cands}")


@torch.no_grad()
def compare_methods(model, stoi, itos, articles, cfg) -> None:
    """実験3:同じ書き出しから、方法ごとに生成して比べる。"""
    g = cfg.generation
    GEN_CHARS, NUM_SAMPLES, NGRAM = g.gen_chars, g.num_samples, g.ngram
    NUM_ARTICLES, PROMPT_BODY_CHARS, TARGET_CHARS = cfg.articles.num_articles, cfg.articles.prompt_body_chars, cfg.articles.target_chars
    rows = {}
    nl = stoi["\n"]
    dec = lambda ids: "".join(itos[i] for i in ids)
    print(f"\n=== 実験3:デコーディングの方法の比較(各 {NUM_ARTICLES} 条、書き出し=条番号+本文 {PROMPT_BODY_CHARS} 文字)===")
    print(f"{'方法':<26}{'一致率(学習)':>10}{'一致率(検証)':>10}{'繰り返し':>8}{'多様性':>8}{'対数確率':>8}")
    examples = {}

    LOG_FLAG = False
    
    for name, spec in cfg.methods.to_dict().items():
        torch.manual_seed(cfg.seed)
        res = {"学習": [], "検証": [], "rep": [], "dist": [], "lp": []}
        for split in ["学習", "検証"]:
            for j, (prompt, truth) in enumerate(articles[split]):
                pid = [stoi.get(c, 0) for c in prompt]
                if spec["kind"] == "beam":
                    
                    if j == 0:
                        LOG_FLAG = False
                    else:
                        LOG_FLAG = False
                        
                    gens = [beam_search(model, torch.tensor([pid]), GEN_CHARS, spec["width"], nl,LOG_FLAG)]
                else:
                    batch = torch.tensor([pid] * NUM_SAMPLES)
                    gens = generate(model, batch, spec, GEN_CHARS, nl)

                texts = [dec(x) for x in gens]
                res[split].append(sum(match_rate(t, truth, TARGET_CHARS) for t in texts) / len(texts))
                res["rep"] += [repeat_rate(t, NGRAM) for t in texts]

                if j == 0:
                    LOG_FLAG = False
                if j != 0:
                    LOG_FLAG = False
                    
                res["lp"] += [avg_logprob(model, pid, x, LOG_FLAG) for x in gens]

                if spec["kind"] == "sample":
                    res["dist"].append(distinct(texts, NGRAM))
                if split == "検証" and j == 0:
                    examples[name] = (prompt, texts[0])
        mean = lambda xs: sum(xs) / len(xs)
        dist = f"{mean(res['dist']):.2f}" if res["dist"] else "  -"
        lp = mean([x for x in res["lp"] if not math.isnan(x)])
        rows[name] = {"train": mean(res["学習"]), "val": mean(res["検証"]), "rep": mean(res["rep"]),
                      "dist": mean(res["dist"]) if res["dist"] else None, "lp": lp}
        print(f"{name:<26}{mean(res['学習']):>10.1%}{mean(res['検証']):>10.1%}"
              f"{mean(res['rep']):>8.1%}{dist:>8}{lp:>8.2f}")
    prompt0, truth0 = articles["検証"][0]
    print(f"\n生成例(検証の条文):{prompt0}")
    print(f"  正解                         : {truth0[:GEN_CHARS]}")
    for name, (_, text) in examples.items():
        print(f"  {name:<28}: {text}")
    return rows, {k: v[1] for k, v in examples.items()}


@torch.no_grad()
def compare_speed(model, cfg) -> None:
    """実験4:KV キャッシュの有無で、生成の時間を比べる。"""
    s = cfg.speed
    SPEED_BATCHES, SPEED_PROMPT_CHARS, SPEED_GEN_CHARS, SPEED_REPEATS = s.batches, s.prompt_chars, s.gen_chars, s.repeats
    FP16_BYTES, m = cfg.kv_size.bytes_per_value, cfg.model
    KV_EXAMPLES = {"第7回のミニGPT": (m.num_layers, m.d_model, m.block_size), **cfg.kv_size.examples.to_dict()}
    rows = {}
    print(f"\n=== 実験4:KV キャッシュの効果(greedy、{SPEED_GEN_CHARS} 文字を生成)===")

    LOG_FLAG = True
    for B in SPEED_BATCHES:
        torch.manual_seed(cfg.seed)

        if LOG_FLAG:
            print("embeddings size: {}".format(model.tok_emb.num_embeddings))


        #model.tok_emb.num_embeddingsはvocab_sizeと同じ
        prompt = torch.randint(1, model.tok_emb.num_embeddings, (B, SPEED_PROMPT_CHARS))
        times = {}
        for label, fn in [("なし", lambda: generate_no_cache(model, prompt, SPEED_GEN_CHARS)),
                          ("あり", lambda: generate(model, prompt, method_spec(cfg, "greedy"), SPEED_GEN_CHARS, None))]:
            best = float("inf")
            for _ in range(SPEED_REPEATS):
                t0 = time.time()
                fn()
                best = min(best, time.time() - t0)
            times[label] = best
        rows[B] = times
        print(f"  バッチ {B:>2}: キャッシュなし {times['なし']:.3f} 秒、あり {times['あり']:.3f} 秒"
              f"(× {times['なし'] / times['あり']:.1f} 速い)")
    print("\nKV キャッシュの大きさ(1系列あたり、16ビット、K と V の2つ)")
    for name, (L, dkv, T) in KV_EXAMPLES.items():
        size = 2 * L * T * dkv * FP16_BYTES
        print(f"  {name:<28} 2 × {L} 層 × {T} トークン × {dkv} 次元 × 2 バイト = {size / GIB:.4g} GiB")
    return rows


def visualize(model, stoi, itos, articles, cfg) -> dict:
    """実験1〜4 を順に行い、保存する結果を返す"""
    result = {}
    show_distribution(model, stoi, itos, cfg)
    show_nucleus_sizes(model, stoi, articles, itos, cfg)
    result["methods"], result["examples"] = compare_methods(model, stoi, itos, articles, cfg)
    result["speed"] = compare_speed(model, cfg)
    return result


# ==================== 実行 ====================
def main() -> None:
    """YAML を読み、第7回のモデルで確認と実験1〜4 を行い、結果を保存する"""
    cfg, run_dir = setup()
    torch.manual_seed(cfg.seed)
    model_path = path_of(cfg.paths.models_dir) / cfg.model_path
    if not model_path.exists():
        sys.exit(f"{model_path} がありません。先に第7回の lesson7_mini_gpt.py を実行してください。")
    model, vocab, _ = load_model(cfg, model_path)
    model.eval()                                     # ドロップアウトを止める
    stoi = {c: i for i, c in enumerate(vocab)}
    articles = load_articles(cfg)
    check_phase(model, stoi, articles, cfg)          # 生成の前に、部品が正しいかを確かめる
    save_result(run_dir, visualize(model, stoi, vocab, articles, cfg))


if __name__ == "__main__":
    main()
