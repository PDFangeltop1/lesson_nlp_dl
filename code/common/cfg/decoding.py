"""文字単位のミニGPT で文章を生成する部品と、生成した文章を測る指標(cfg 版)。

部品と初出の回(すべて 第9回 lesson9_decoding.py):
    forward_cached                                       KV キャッシュつきの順伝播
    top_k_filter, top_p_filter, apply_rep_penalty, choose_next   次の 1 文字の選び方
    generate, beam_search                                生成
    ngrams, repeat_rate, distinct, match_rate, avg_logprob       評価の指標

ngrams には、もとは docstring がなかったので、ここで 1 行足した(中身は変えていない)。
文脈の長さとヘッド数は、渡されたモデルから読む(model.block_size、model.blocks[0].attn.num_heads)。
ほかの部品には、もともと設定の定数がない(生成の設定は引数の辞書で受け取る)。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from common.cfg.minigpt import MiniGPT

# ==================== KV キャッシュつきの順伝播 ====================
@torch.no_grad()
def forward_cached(model: MiniGPT, idx: torch.Tensor, cache: list | None):
    """新しいトークン idx (B, Tn) だけを計算する。過去の K・V は cache から使う。
    返り値:ロジット (B, Tn, V) と、更新した cache(層ごとの (K, V)、各 (B, h, T, dk))。
    初出:第9回 lesson9_decoding.py"""
    B, Tn = idx.shape
    start = 0 if cache is None else cache[0][0].size(2)          # すでに処理した長さ
    assert start + Tn <= model.block_size, "学習型の位置埋め込みなので BLOCK_SIZE を超えられない"
    pos = torch.arange(start, start + Tn)
    x = model.tok_emb(idx) + model.pos_emb(pos)
    new_cache = []
    for i, blk in enumerate(model.blocks):
        att = blk.attn
        d = x.size(-1)
        h, dk = att.num_heads, d // att.num_heads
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
    """上位 k 個以外を -inf にする。
    初出:第9回 lesson9_decoding.py"""
    kth = torch.topk(logits, k).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """確率の高い順に足していき、合計が初めて p 以上になるところまでを残す(nucleus)。
    初出:第9回 lesson9_decoding.py"""
    probs = F.softmax(logits, dim=-1)
    sorted_p, order = probs.sort(dim=-1, descending=True)
    before = sorted_p.cumsum(dim=-1) - sorted_p                  # 自分より上位の確率の合計
    remove_sorted = before >= p                                  # すでに p に届いていたら捨てる
    remove = remove_sorted.scatter(-1, order, remove_sorted)     # 元の並びに戻す
    return logits.masked_fill(remove, float("-inf"))


def apply_rep_penalty(logits: torch.Tensor, seq: torch.Tensor, penalty: float) -> torch.Tensor:
    """すでに出た文字のロジットを弱める(正なら割り、負なら掛ける:CTRL の方式)。
    初出:第9回 lesson9_decoding.py"""
    out = logits.clone()
    for b in range(seq.size(0)):
        used = seq[b].unique()
        val = out[b, used]
        out[b, used] = torch.where(val > 0, val / penalty, val * penalty)
    return out


def choose_next(logits: torch.Tensor, seq: torch.Tensor, cfg: dict) -> torch.Tensor:
    """設定に従って、最後の位置のロジット (B, V) から次の文字 (B, 1) を選ぶ。
    初出:第9回 lesson9_decoding.py"""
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
    """KV キャッシュを使って1文字ずつ生成する。prompt: (B, Tp)。生成部分だけを返す(改行で止める)。
    初出:第9回 lesson9_decoding.py"""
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
def beam_search(model, prompt: torch.Tensor, n: int, width: int, stop_id: int, LOG_FLAG: bool) -> list[int]:
    """ビームサーチ(1つの書き出し)。対数確率の合計が大きい候補を width 個残す。
    改行で終わった候補は「完成」として取っておき、最後に長さで割った平均で選ぶ。
    初出:第9回 lesson9_decoding.py"""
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
    """文字列 s の n-gram(n 文字ずつずらした部分文字列)の一覧。
    初出:第9回 lesson9_decoding.py"""
    return [s[i:i + n] for i in range(len(s) - n + 1)]


def repeat_rate(s: str, n: int) -> float:
    """1つの文の中で、前に出た n-gram をもう一度使った割合。
    初出:第9回 lesson9_decoding.py"""
    grams = ngrams(s, n)
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def distinct(samples: list[str], n: int) -> float:
    """同じ書き出しからの複数の生成で、異なる n-gram の割合(多いほど多様)。
    初出:第9回 lesson9_decoding.py"""
    grams = [x for s in samples for x in ngrams(s, n)]
    return 0.0 if not grams else len(set(grams)) / len(grams)


def match_rate(gen: str, truth: str, n: int) -> float:
    """先頭から n 文字を位置ごとに比べ、正解と同じ文字の割合。
    初出:第9回 lesson9_decoding.py"""
    return sum(a == b for a, b in zip(gen[:n], truth[:n])) / n


@torch.no_grad()
def avg_logprob(model, prompt: list[int], gen: list[int], LOG_FLAG: bool) -> float:
    """生成した文字列の、モデル自身による1文字あたりの対数確率(温度をかける前の分布で)。
    初出:第9回 lesson9_decoding.py"""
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
