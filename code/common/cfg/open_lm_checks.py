"""オープンモデルを替えたら必ず通す確認(確認3・4・7〜11)。
手順は notes/model_switch_checklist.md。
2026-12-24 に open_lm.py から分けた(中身は変えていない)。

使う項目:cfg.model.base_name, instruct_name, attn_impl, cfg.eval.general_prompts, cfg.aozora.mix_chunk, forget_chunk
"""
from __future__ import annotations

import torch

from common.cfg import open_lm
from common.cfg.legal_sft import IGNORE
from common.cfg.open_lm import (encode, free_memory, instruct_prompt, load_model, load_tokenizer, model_dtype,
                                model_version, tokenize_batch)


def check_mask(tok, data: dict) -> None:
    """確認3:マスクありの正解ラベルを decode すると回答に戻り、マスクなしでは入力全体がラベルになることを確かめる。
    回答の途中に BOS などが入ると、ここで止まる。"""
    p, a = data["train"][0]
    #print("p: {}".format(p))
    x, y = encode(tok, p, a, True)
    #print("x: {}".format(x))
    #print("y: {}".format(y))    
    
    shown = tok.decode([t for t in y if t != IGNORE])
    #print("shown: {}".format(shown))        
    assert shown == a, (shown, a)
    x2, y2 = encode(tok, p, a, False)
    assert y2 == x2
    print(f"[確認3] OK:マスクありの正解ラベルを戻すと回答と一致する {shown!r}。マスクなしでは入力全体がラベル")


def check_lengths(tok, data: dict) -> None:
    """確認4:学習の例のトークン数と、文字数あたりのトークン数を表示する(トークナイザの日本語の切り方の目安)。"""
    lens = [len(encode(tok, p, a, True)[0]) for p, a in data["train"]]
    chars = sum(len(p + a) for p, a in data["train"])
    print(f"[確認4] 学習の例のトークン数:最小 {min(lens)}、平均 {sum(lens) / len(lens):.0f}、最大 {max(lens)}。"
          f"条文の文字数あたりのトークン数の目安 {sum(lens) / chars:.2f}")


def check_padding_nan(tok, cfg) -> None:
    """確認7:長さの違う文を左詰めの詰め物でまとめて入力しても、出力に NaN が出ないことを確かめる。
    初出:補講10b lesson10b_open_lm_sft.py(2026-12-23 に open_lm へ移した)"""
    model = load_model(cfg.model.base_name, cfg).eval()
    tok.padding_side = "left"
    b = tokenize_batch(tok, list(cfg.eval.general_prompts) + ["民法第九条の条文:"])
    tok.padding_side = "right"
    with torch.no_grad():
        bad = torch.isnan(model(**b).logits).any().item()
    del model
    free_memory()
    assert not bad, f"注意の実装 {cfg.model.attn_impl} で、詰め物のある入力の出力に NaN が出ました"
    print(f"[確認7] OK:注意の実装 {cfg.model.attn_impl} で、詰め物のある入力の出力に NaN は出ない")


def check_d_context(tok, train: list, rows: list) -> None:
    """確認11:課題D の文脈を損失から外したとき(train.ignore_d_context)、最初の課題D の例で、損失がかかる部分を表示する。
    初出:補講10c(2026-12-23 に lesson10b_open_lm_sft.py の train_phase から関数にした)"""
    k = next(i for i, (p, _) in enumerate(train) if p.startswith("条文 "))
    shown = tok.decode([t for t in rows[k][1] if t != IGNORE])
    print(f"[確認11] 課題D の文脈を損失から外した。損失がかかる部分:{shown!r}")


def check_chat_template(prompt: str, cfg) -> None:
    """確認8:Instruct 版に渡すプロンプトの文字列と、先頭のトークン列を表示する(テンプレートはモデルごとに違うため)。"""
    tok = load_tokenizer(cfg.model.instruct_name, cfg)
    text = instruct_prompt(tok, prompt, cfg)
    ids = tok(text)["input_ids"]
    print(f"[確認8] Instruct 版({cfg.model.instruct_name})のプロンプト(改行は ⏎ で表示):{text.replace(chr(10), '⏎')}")
    print(f"        先頭のトークン {tok.convert_ids_to_tokens(ids[:6])}、BOS の数 {ids.count(tok.bos_token_id) if tok.bos_token_id is not None else 0}")


def check_memory(model, cfg) -> None:
    """確認9:重み・勾配・AdamW の記録に要るメモリを見積もり、MPS で使えるメモリの目安を超えそうなら警告する。
    (途中の計算の分は含まない。1.8B を fp32 で学習したときは、メモリが限界で NaN が出た)"""
    n = sum(p.numel() for p in model.parameters())
    need = n * model_dtype(cfg).itemsize * 4 / 2**30                # 重み・勾配・AdamW の2つの記録(どれも model.dtype)
    limit = torch.mps.recommended_max_memory() / 2**30 if open_lm.DEVICE == "mps" else float("inf")
    print(f"[確認9] パラメータ {n / 1e9:.2f}B、重み+勾配+AdamW の見積もり {need:.1f}GB(使えるメモリの目安 {limit:.1f}GB)")
    if need > 0.8 * limit:
        print("[確認9] 注意:見積もりが目安の 8 割を超えています。スワップで遅くなったり、NaN が出たりすることがあります")


def check_context(model, tok, data: dict, cfg) -> None:
    """確認10:学習の一番長い例と青空文庫の片が、モデルの扱える長さ(max_position_embeddings)に収まることを確かめる。"""
    longest = max(len(encode(tok, p, a, True)[0]) for p, a in data["train"])
    need = max(longest, cfg.aozora.mix_chunk, cfg.aozora.forget_chunk)
    limit = getattr(model.config, "max_position_embeddings", None)
    assert limit is None or need <= limit, f"入力 {need} トークンが、モデルの扱える長さ {limit} を超えています"
    print(f"[確認10] OK:一番長い入力 {need} トークンは、モデルの扱える長さ {limit} に収まる。モデルの版 {model_version(model)}")
