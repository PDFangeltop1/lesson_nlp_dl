"""第9回:生成とデコーディング(greedy、ビームサーチ、温度、top-k、top-p、繰り返しペナルティ、KV キャッシュ)

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson9_decoding.py
第7回で学習・保存したミニGPT(models/lesson7/lesson7_mini_gpt.pt)を読み込んで使う。学習はしない。
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lesson7_mini_gpt as g  # noqa: E402

# ==================== 設定 ====================
SEED = 0                    # 乱数のシード
NUM_ARTICLES = 20           # 評価に使う条文の数(学習用・検証用それぞれ)
PROMPT_BODY_CHARS = 10      # 書き出しに含める本文の文字数(条番号のあとに続ける)
TARGET_CHARS = 40           # 正解と比べる文字数
GEN_CHARS = 80              # 生成する最大の文字数(改行が出たら止める)
NUM_SAMPLES = 3             # 同じ書き出しから何回生成するか(多様性を測る)
NGRAM = 4                   # 繰り返し・多様性を測る n-gram の長さ
TEMPERATURE = 0.8           # 温度サンプリングの温度
TOP_K = 20                  # top-k の k
TOP_P = 0.9                 # top-p の p
WIDE_NUCLEUS = 100          # 実験2:候補がこの数以上残る位置を「候補が多い位置」として表示する
NUM_WIDE_EXAMPLES = 5       # 実験2:表示する例の数
WIDE_CONTEXT_CHARS = 30     # 実験2:例ごとに表示する直前の文字数
WIDE_TOP_CANDS = 10         # 実験2:例ごとに表示する候補の数(確率の高い順)
BEAM_WIDTH = 4              # ビームの幅
REP_PENALTY = 1.3           # 繰り返しペナルティの強さ(1.0 で無効)
TEMPS_TO_SHOW = [0.5, 1.0, 1.5]   # 分布の変化を見せる温度
TOP_TO_SHOW = 8             # 表示する上位の文字数
DIST_PROMPT = "第九条 成年被後見人の法律行為は、"   # 分布を見る書き出し
SPEED_BATCHES = [1, 16]     # 速度を測るバッチサイズ
SPEED_PROMPT_CHARS = 8      # 速度を測るときの書き出しの長さ
SPEED_GEN_CHARS = 110       # 速度を測るときに生成する文字数(合計が BLOCK_SIZE 以下)
SPEED_REPEATS = 3           # 速度を測る回数(最小値を使う)
CACHE_TOL = 1e-4            # KV キャッシュありとなしの出力の差の許容値
FP16_BYTES = 2              # 16ビットの数1つのバイト数
GIB = 1024 ** 3             # 1 GiB のバイト数
KV_EXAMPLES = {             # 名前: (層の数, K・V の次元 = KVヘッド数 × ヘッドの次元, 文脈長)
    "第7回のミニGPT": (g.NUM_LAYERS, g.D_MODEL, g.BLOCK_SIZE),
    "Llama 2 7B(MHA、32ヘッド)": (32, 4096, 4096),
    "Llama 3 8B(GQA、KVは8ヘッド)": (32, 1024, 8192),
}

METHODS = {                 # 名前: 生成の設定
    "greedy": dict(kind="greedy"),
    f"ビーム(幅{BEAM_WIDTH})": dict(kind="beam"),
    f"温度 {TEMPERATURE}": dict(kind="sample", temperature=TEMPERATURE),
    f"温度 {TEMPERATURE}+top-k {TOP_K}": dict(kind="sample", temperature=TEMPERATURE, top_k=TOP_K),
    f"温度 {TEMPERATURE}+top-p {TOP_P}": dict(kind="sample", temperature=TEMPERATURE, top_p=TOP_P),
    f"greedy+繰り返しペナルティ {REP_PENALTY}": dict(kind="greedy", rep_penalty=REP_PENALTY),
}


# ==================== KV キャッシュつきの順伝播 ====================
@torch.no_grad()
def forward_cached(model: g.MiniGPT, idx: torch.Tensor, cache: list | None):
    """新しいトークン idx (B, Tn) だけを計算する。過去の K・V は cache から使う。
    返り値:ロジット (B, Tn, V) と、更新した cache(層ごとの (K, V)、各 (B, h, T, dk))。"""
    B, Tn = idx.shape
    start = 0 if cache is None else cache[0][0].size(2)          # すでに処理した長さ
    assert start + Tn <= g.BLOCK_SIZE, "学習型の位置埋め込みなので BLOCK_SIZE を超えられない"
    pos = torch.arange(start, start + Tn)
    x = model.tok_emb(idx) + model.pos_emb(pos)
    new_cache = []
    for i, blk in enumerate(model.blocks):
        att = blk.attn
        d = x.size(-1)
        h, dk = g.NUM_HEADS, d // g.NUM_HEADS
        q, k, v = att.qkv(blk.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, Tn, h, dk).transpose(1, 2) for t in (q, k, v))
        if cache is not None:                                    # 過去の K・V の後ろにつなぐ
            k = torch.cat([cache[i][0], k], dim=2)
            v = torch.cat([cache[i][1], v], dim=2)
        new_cache.append((k, v))
        s = q @ k.transpose(-2, -1) / math.sqrt(dk)              # (B, h, Tn, start+Tn)
        mask = torch.ones(Tn, start + Tn, dtype=torch.bool).tril(diagonal=start)
        s = s.masked_fill(~mask, float("-inf"))                  # 新しい位置どうしの未来を隠す
        o = (F.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(B, Tn, d)
        x = x + att.proj(o)
        x = x + blk.ffn(blk.ln2(x))
    return model.head(model.ln_f(x)), new_cache


# ==================== 次の1文字の選び方 ====================
def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """上位 k 個以外を -inf にする。"""
    kth = torch.topk(logits, k).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """確率の高い順に足していき、合計が初めて p 以上になるところまでを残す(nucleus)。"""
    probs = F.softmax(logits, dim=-1)
    sorted_p, order = probs.sort(dim=-1, descending=True)
    before = sorted_p.cumsum(dim=-1) - sorted_p                  # 自分より上位の確率の合計
    remove_sorted = before >= p                                  # すでに p に届いていたら捨てる
    remove = remove_sorted.scatter(-1, order, remove_sorted)     # 元の並びに戻す
    return logits.masked_fill(remove, float("-inf"))


def apply_rep_penalty(logits: torch.Tensor, seq: torch.Tensor, penalty: float) -> torch.Tensor:
    """すでに出た文字のロジットを弱める(正なら割り、負なら掛ける:CTRL の方式)。"""
    out = logits.clone()
    for b in range(seq.size(0)):
        used = seq[b].unique()
        val = out[b, used]
        out[b, used] = torch.where(val > 0, val / penalty, val * penalty)
    return out


def choose_next(logits: torch.Tensor, seq: torch.Tensor, cfg: dict) -> torch.Tensor:
    """設定に従って、最後の位置のロジット (B, V) から次の文字 (B, 1) を選ぶ。"""
    if cfg.get("rep_penalty", 1.0) != 1.0:
        logits = apply_rep_penalty(logits, seq, cfg["rep_penalty"])
    if cfg["kind"] == "greedy":
        return logits.argmax(-1, keepdim=True)
    logits = logits / cfg["temperature"]
    if "top_k" in cfg:
        logits = top_k_filter(logits, cfg["top_k"])
    if "top_p" in cfg:
        logits = top_p_filter(logits, cfg["top_p"])
    return torch.multinomial(F.softmax(logits, dim=-1), 1)


# ==================== 生成 ====================
@torch.no_grad()
def generate(model, prompt: torch.Tensor, cfg: dict, n: int, stop_id: int | None) -> list[list[int]]:
    """KV キャッシュを使って1文字ずつ生成する。prompt: (B, Tp)。生成部分だけを返す(改行で止める)。"""
    logits, cache = forward_cached(model, prompt, None)          # 書き出しはまとめて1回で処理
    seq, out = prompt, []
    for _ in range(n):
        nxt = choose_next(logits[:, -1], seq, cfg)
        seq = torch.cat([seq, nxt], dim=1)
        out.append(nxt)
        if stop_id is not None and bool((torch.cat(out, 1) == stop_id).any(1).all()):
            break                                                 # 全員が改行を出したら終わり
        logits, cache = forward_cached(model, nxt, cache)
    gen = torch.cat(out, dim=1).tolist()
    return [r[:r.index(stop_id)] if stop_id in r else r for r in gen]


@torch.no_grad()
def generate_no_cache(model, prompt: torch.Tensor, n: int) -> torch.Tensor:
    """比較用:毎回、全体を最初から計算し直す greedy。"""
    #seq shape: batch_size*文の長さ
    
    seq = prompt
    for _ in range(n):
        logits, _ = model(seq)
        seq = torch.cat([seq, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return seq[:, prompt.size(1):]


@torch.no_grad()
def beam_search(model, prompt: torch.Tensor, n: int, width: int, stop_id: int, LOG_FLAG: bool) -> list[int]:
    """ビームサーチ(1つの書き出し)。対数確率の合計が大きい候補を width 個残す。
    改行で終わった候補は「完成」として取っておき、最後に長さで割った平均で選ぶ。"""
    beams = [(0.0, [])]                                          # (対数確率の合計, 生成した文字)
    finished = []
    for cur_idx in range(n):
        cands = []
        seqs = torch.tensor([prompt.tolist()[0] + b for _, b in beams])
        logp = F.log_softmax(model(seqs)[0][:, -1], dim=-1)      # (候補数, V)
        top_lp, top_id = logp.topk(width, dim=-1)
        
        if(cur_idx <= 3 and LOG_FLAG):
            print("[{}]: seqs shape: {}".format(cur_idx,seqs.shape))
            print("  top_lp shape: {}, top_id shape: {}".format(top_lp.shape, top_id.shape))
            print("  top_lp tolist length: {}".format(len(top_lp.tolist())))
      
        #len(top_lp.tolist()) は4である
        for (score, toks), lps, ids in zip(beams, top_lp.tolist(), top_id.tolist()):
            for lp, t in zip(lps, ids):
                cands.append((score + lp, toks + [t]))

        if(cur_idx <= 3 and LOG_FLAG):
            print("  cands length: {}".format(len(cands)))            
        
        cands.sort(key=lambda c: c[0], reverse=True)
        beams = []
        for score, toks in cands:
            if toks[-1] == stop_id:
                finished.append((score / len(toks), toks[:-1]))
            elif len(beams) < width:
                beams.append((score, toks))
        if not beams:
            break
        
    if(LOG_FLAG):
        print("before plus: finished length : {}".format(len(finished)))
        
    finished += [(s / max(len(t), 1), t) for s, t in beams]

    if(LOG_FLAG):
        print("after plus: finished length : {}".format(len(finished)))
    
    return max(finished, key=lambda c: c[0])[1]


# ==================== 評価の指標 ====================
def ngrams(s: str, n: int) -> list[str]:
    return [s[i:i + n] for i in range(len(s) - n + 1)]


def repeat_rate(s: str, n: int) -> float:
    """1つの文の中で、前に出た n-gram をもう一度使った割合。"""
    grams = ngrams(s, n)
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def distinct(samples: list[str], n: int) -> float:
    """同じ書き出しからの複数の生成で、異なる n-gram の割合(多いほど多様)。"""
    grams = [x for s in samples for x in ngrams(s, n)]
    return 0.0 if not grams else len(set(grams)) / len(grams)


def match_rate(gen: str, truth: str, n: int) -> float:
    """先頭から n 文字を位置ごとに比べ、正解と同じ文字の割合。"""
    return sum(a == b for a, b in zip(gen[:n], truth[:n])) / n


@torch.no_grad()
def avg_logprob(model, prompt: list[int], gen: list[int], LOG_FLAG: bool) -> float:
    """生成した文字列の、モデル自身による1文字あたりの対数確率(温度をかける前の分布で)。"""
    if not gen:
        return float("nan")
    seq = torch.tensor([prompt + gen])

    if LOG_FLAG:
        #tmp_logits:  1*文の長さ*vocab_size
        #tmp_logp: 文の長さ*vocab_size
        tmp_logits = model(seq[:, :-1])[0]
        print("tmp logits shape: {}".format(tmp_logits.shape))
        tmp_logp = F.log_softmax(tmp_logits, dim=-1)[0]
        print("tmp logp shape: {}".format(tmp_logp.shape))
        
    logp = F.log_softmax(model(seq[:, :-1])[0], dim=-1)[0]
    tgt = seq[0, 1:]

    #正解文の書き出し文以降の位置に対して、正解ワードに対応するモデルの出力であるlogpを取り出して、
    lp = logp[torch.arange(len(tgt)), tgt][len(prompt) - 1:]

    if LOG_FLAG:
        fst = logp[torch.arange(len(tgt)), tgt]
        snd = fst[len(prompt) - 1:]
        print("fst : {}, snd : {}".format(fst.shape, snd.shape))        
        print("lp shape: {}".format(lp.shape))
        
    return lp.mean().item()


# ==================== データ ====================
def load_articles(vocab: list[str]) -> dict[str, list[tuple[str, str]]]:
    """条文を (書き出し, 続きの正解) に分ける。学習用・検証用から NUM_ARTICLES 個ずつ等間隔に選ぶ。"""
    lines = g.TXT_PATH.read_text(encoding="utf-8").splitlines()
    split = {
        "学習": [l for i, l in enumerate(lines) if i % g.VAL_EVERY != g.VAL_EVERY - 1],
        "検証": [l for i, l in enumerate(lines) if i % g.VAL_EVERY == g.VAL_EVERY - 1],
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
def check_phase(model, stoi, articles) -> None:
    """KV キャッシュが正しいか、フィルタが正しいかを、生成の前に確かめる。"""
    torch.manual_seed(SEED)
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
    a = generate(model, p[:, :half], METHODS["greedy"], 30, None)[0]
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
def show_distribution(model, stoi, itos) -> None:
    """実験1:次の1文字の分布が、温度でどう変わるか。"""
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
def show_nucleus_sizes(model, stoi, articles, itos) -> None:
    """実験2:top-p で残る文字数は、位置によってどれだけ変わるか(top-k は常に k 個)。
    あわせて、候補が多く残る位置の例を、直前の文脈・正解・上位の候補と一緒に表示する。"""
    sizes = []
    wide_examples = []                                   # 候補が多い位置の例(表示用)
    for prompt, truth in articles["検証"]:
        text = (prompt + truth)[:g.BLOCK_SIZE]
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
def compare_methods(model, stoi, itos, articles) -> None:
    """実験3:同じ書き出しから、方法ごとに生成して比べる。"""
    nl = stoi["\n"]
    dec = lambda ids: "".join(itos[i] for i in ids)
    print(f"\n=== 実験3:デコーディングの方法の比較(各 {NUM_ARTICLES} 条、書き出し=条番号+本文 {PROMPT_BODY_CHARS} 文字)===")
    print(f"{'方法':<26}{'一致率(学習)':>10}{'一致率(検証)':>10}{'繰り返し':>8}{'多様性':>8}{'対数確率':>8}")
    examples = {}

    LOG_FLAG = False
    
    for name, cfg in METHODS.items():
        torch.manual_seed(SEED)
        res = {"学習": [], "検証": [], "rep": [], "dist": [], "lp": []}
        for split in ["学習", "検証"]:
            for j, (prompt, truth) in enumerate(articles[split]):
                pid = [stoi.get(c, 0) for c in prompt]
                if cfg["kind"] == "beam":
                    
                    if j == 0:
                        LOG_FLAG = False
                    else:
                        LOG_FLAG = False
                        
                    gens = [beam_search(model, torch.tensor([pid]), GEN_CHARS, BEAM_WIDTH, nl,LOG_FLAG)]
                else:
                    batch = torch.tensor([pid] * NUM_SAMPLES)
                    gens = generate(model, batch, cfg, GEN_CHARS, nl)

                texts = [dec(x) for x in gens]
                res[split].append(sum(match_rate(t, truth, TARGET_CHARS) for t in texts) / len(texts))
                res["rep"] += [repeat_rate(t, NGRAM) for t in texts]

                if j == 0:
                    LOG_FLAG = False
                if j != 0:
                    LOG_FLAG = False
                    
                res["lp"] += [avg_logprob(model, pid, x, LOG_FLAG) for x in gens]

                if cfg["kind"] == "sample":
                    res["dist"].append(distinct(texts, NGRAM))
                if split == "検証" and j == 0:
                    examples[name] = (prompt, texts[0])
        mean = lambda xs: sum(xs) / len(xs)
        dist = f"{mean(res['dist']):.2f}" if res["dist"] else "  -"
        lp = mean([x for x in res["lp"] if not math.isnan(x)])
        print(f"{name:<26}{mean(res['学習']):>10.1%}{mean(res['検証']):>10.1%}"
              f"{mean(res['rep']):>8.1%}{dist:>8}{lp:>8.2f}")
    prompt0, truth0 = articles["検証"][0]
    print(f"\n生成例(検証の条文):{prompt0}")
    print(f"  正解                         : {truth0[:GEN_CHARS]}")
    for name, (_, text) in examples.items():
        print(f"  {name:<28}: {text}")


@torch.no_grad()
def compare_speed(model) -> None:
    """実験4:KV キャッシュの有無で、生成の時間を比べる。"""
    print(f"\n=== 実験4:KV キャッシュの効果(greedy、{SPEED_GEN_CHARS} 文字を生成)===")

    LOG_FLAG = True
    for B in SPEED_BATCHES:
        torch.manual_seed(SEED)

        if LOG_FLAG:
            print("embeddings size: {}".format(model.tok_emb.num_embeddings))


        #model.tok_emb.num_embeddingsはvocab_sizeと同じ
        prompt = torch.randint(1, model.tok_emb.num_embeddings, (B, SPEED_PROMPT_CHARS))
        times = {}
        for label, fn in [("なし", lambda: generate_no_cache(model, prompt, SPEED_GEN_CHARS)),
                          ("あり", lambda: generate(model, prompt, METHODS["greedy"], SPEED_GEN_CHARS, None))]:
            best = float("inf")
            for _ in range(SPEED_REPEATS):
                t0 = time.time()
                fn()
                best = min(best, time.time() - t0)
            times[label] = best
        print(f"  バッチ {B:>2}: キャッシュなし {times['なし']:.3f} 秒、あり {times['あり']:.3f} 秒"
              f"(× {times['なし'] / times['あり']:.1f} 速い)")
    print("\nKV キャッシュの大きさ(1系列あたり、16ビット、K と V の2つ)")
    for name, (L, dkv, T) in KV_EXAMPLES.items():
        size = 2 * L * T * dkv * FP16_BYTES
        print(f"  {name:<28} 2 × {L} 層 × {T} トークン × {dkv} 次元 × 2 バイト = {size / GIB:.4g} GiB")


def visualize(model, stoi, itos, articles) -> None:
    #show_distribution(model, stoi, itos)
    #show_nucleus_sizes(model, stoi, articles, itos)
    #compare_methods(model, stoi, itos, articles)
    compare_speed(model)


# ==================== 実行 ====================
def main() -> None:
    torch.manual_seed(SEED)
    if not g.MODEL_PATH.exists():
        sys.exit(f"{g.MODEL_PATH} がありません。先に第7回の lesson7_mini_gpt.py を実行してください。")
    model, vocab, _ = g.load_model()
    model.eval()                                     # ドロップアウトを止める
    stoi = {c: i for i, c in enumerate(vocab)}
    articles = load_articles(vocab)
    check_phase(model, stoi, articles)               # 生成の前に、部品が正しいかを確かめる
    visualize(model, stoi, vocab, articles)


if __name__ == "__main__":
    main()
