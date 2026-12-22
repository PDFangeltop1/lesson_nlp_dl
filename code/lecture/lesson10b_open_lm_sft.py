"""第10回の補講:オープンモデル(YAML の model で指定。補講10b は Qwen2.5-0.5B、補講10c は llm-jp-3-440m)で SFT をやり直す。
(2026-12-21 に lesson10b_qwen_sft.py から名前を変えた。モデルによる違いは common/cfg/open_lm.py で吸収する)

実行方法:review_nlp_dl フォルダで(オープンモデルの学習は、1回の実行で1つの設定だけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_open_lm_sft.py --config dir_lesson_nlp_dl/configs/lesson10b/qwen_sft/4_mask.yaml
        # 1つの設定を学習(学習済みのモデルがあれば読み込む)・評価して保存
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_open_lm_sft.py            # 保存済みの全設定の結果を読み込んで表を表示(約 1 分)
        # 結果の場所は DEFAULT_CONFIG_DIR の最初の YAML の paths.results_dir から決める。別のフォルダの YAML なら summary --config <YAML>
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_open_lm_sft.py measure --config dir_lesson_nlp_dl/configs/lesson10b/qwen_sft/4_mask.yaml
        # 1つの設定の最初の 10 ステップの時間とメモリだけ測る(保存しない)

やること
- 第10回と同じ民法の条文から、課題A・B・C(と新しい課題D)の指示データを作る
- model.base_name(事前学習のみの版)に、3つの設定で SFT をする:マスクなし / マスクあり / マスクあり+混合(青空文庫)
- SFT の前後と、model.instruct_name(開発元が SFT・RLHF をした版)を、同じ問題で比べる
- 破滅的忘却を、学習に使っていない青空文庫の作品の損失で測る

設定はパス(入力・出力)・デバイス・表示も含めて、すべて YAML に書く。
評価の結果は paths.results_dir/<YAML の名前>/ に保存する(YAML 化の前の結果は paths.legacy_result_dir/*.json に残してある)。
学習したモデルは、YAML の save_dir(paths.models_dir の下)に保存する。マスクありは models/lesson10b/lesson10b_sft_mask/(第11回の補講で使う)。
別の設定で回すときは、YAML をコピーして値と name・save_dir を直し、--config で指定する。
"""
from __future__ import annotations

import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import ConfigError, load_config, parse_args, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.train import lr_at  # noqa: E402  学習率(ウォームアップ → コサイン減衰)
from common.cfg.legal_sft import IGNORE, build_sft_data_abcd, check_counts, check_no_leak, show_examples  # noqa: E402  課題A〜D のデータと確認
from common.cfg import open_lm  # noqa: E402  open_lm.DEVICE を読むため
from common.cfg.open_lm import (init_device, load_model, free_memory, encode, d_context_chars, batch_backward,  # noqa: E402  オープンモデルの部品
                             generate, instruct_prompt, aozora_chunks, tokenize_batch,
                             check_mask, check_lengths, check_chat_template, check_memory, check_context,
                             load_tokenizer, model_version)
from common.cfg.legal_eval import is_refusal, score, ngram_f1, gold_loss, forget_loss  # noqa: E402  採点の部品
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第10回のファイルが先に決めていたログの形(第10回を読まなくなったので、ここで決める)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)

# ==================== 設定 ====================
# 実験の設定は YAML(configs/lesson10b/qwen_sft/)に書く。関数には cfg として渡す。

# パス・デバイス・表示も YAML に書く(paths, device, measure, log, show)。

# --- コードの仕組みそのもの(設定ではないのでコードに書く)---
DEFAULT_CONFIG_DIR = CONFIGS_DIR / "lesson10b" / "qwen_sft"   # まとめのモードで、結果の場所を知るために読む YAML のフォルダ
TRAIN_KEYS = ["setting", "seed", "model", "data", "sft", "train", "aozora"]   # 学習の結果に関わる項目(モデルの使い回しの確認で比べる)
DATA_KEYS = ["data", "sft", "aozora", "eval"]   # データの作り方と評価に関わる項目(まとめのとき、保存した結果と比べる)
SETTINGS = ["事前学習のみ", "Instruct版", "マスクなし", "マスクあり", "マスクあり+混合"]  # YAML の setting に書ける値
A_GROUPS = ["A/SFT学習", "A/SFT未使用", "A/未学習"]   # ゆるい指標と正解の損失を測る課題A のグループ


# ==================== データ ====================
# ==================== 学習の部品 ====================
def retry_backward(compute, params, cfg) -> tuple[float, float, int, bool]:
    """compute(勾配を空にして順伝播・逆伝播し、損失を返す関数)を呼び、勾配のノルムが cfg.train.gnorm_limit 以下になるまで計算し直す。
    MPS では、逆伝播の勾配がときどき(ランダムに)異常に大きくなる。CPU では起きない。そこで、超えたらキャッシュを空けて同じバッチで計算し直す。
    計算し直しは cfg.train.max_retry 回まで。(損失、クリップする前の勾配のノルム、計算し直した回数、使ってよい勾配か) を返す。"""
    retries = 0
    for attempt in range(cfg.train.max_retry + 1):
        loss = compute()
        #clip_grad_normが返すのは、クリップする前の勾配のノルム
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip).item()
        if math.isfinite(gnorm) and gnorm <= cfg.train.gnorm_limit:
            return loss, gnorm, retries, True
        if attempt < cfg.train.max_retry:
            retries += 1
            free_memory()                                    # MPS のキャッシュを空けてから計算し直す
    return loss, gnorm, retries, False


def train_phase(tok, data: dict, setting: str, mix_chunks: list, cfg, max_steps: int | None = None) -> tuple:
    """SFT をする。setting は マスクなし / マスクあり / マスクあり+混合。損失の記録とモデルを返す。
    マスクと、promptのトークンにロスをかけるかどうかを調整する仕組み
    """
    
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    model = load_model(cfg.model.base_name, cfg)
    check_memory(model, cfg)                       # 確認9:学習に要るメモリの見積もり
    check_context(model, tok, data, cfg)           # 確認10:扱える長さとモデルの版
    model.train()
    model.config.use_cache = False
    if cfg.train.to_dict().get("gradient_checkpointing", True):  # 書いていなければ true(今までどおり)
        model.gradient_checkpointing_enable()      # 途中の計算を保存せず、逆伝播で計算し直す(メモリが減り、この Mac では速くなった)
        # 注意:MPS では、これを使うと特定の入力で勾配が異常に大きくなる(notes/bug_log.md 2026-12-22)
    mask = setting != "マスクなし"
    mix = setting == "マスクあり+混合"
    ignore_d = cfg.train.to_dict().get("ignore_d_context", False)   # 課題D の文脈だけ損失から外す(マスクなしで使う。notes/mask_d_context.md)
    rows = [encode(tok, p, a, mask, d_context_chars(p, cfg.sft.q_prefix) if ignore_d else 0) for p, a in data["train"]]
    if ignore_d:
        k = next(i for i, (p, _) in enumerate(data["train"]) if p.startswith("条文 "))
        shown = tok.decode([t for t in rows[k][1] if t != IGNORE])
        print(f"[確認11] 課題D の文脈を損失から外した。損失がかかる部分:{shown!r}")
    n_sft = int(cfg.train.batch_size * (1 - cfg.train.mix_rate)) if mix else cfg.train.batch_size       # バッチの中の SFT の例の数
    total = cfg.train.epochs * len(rows) // n_sft                          # SFT の例を見る回数を、どの設定でも cfg.train.epochs 周にそろえる
    if max_steps:
        total_run = max_steps
    else:
        total_run = total
    opt = open_lm.make_optimizer(model.parameters(), cfg.train.max_lr, cfg)
    order, hist, gnorms, retries, skipped, t0 = [], [], [], 0, [], time.time()
    max_skip = cfg.train.to_dict().get("max_skip", 0)   # 書いていなければ 0(今までどおり、飛ばさずに止める)
    for step in range(total_run):
        if len(order) < n_sft:
            idx = list(range(len(rows)))
            rng.shuffle(idx)
            order += idx
        batch = [rows[i] for i in order[:n_sft]]
        order = order[n_sft:]
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, cfg, total)
        ch = [rng.choice(mix_chunks) for _ in range(cfg.train.batch_size - n_sft)] if mix else []

        def compute():
            """勾配を空にして、このバッチの勾配をためる。(全体の損失, SFT の損失) を返す。"""
            opt.zero_grad(set_to_none=True)
            loss_sft = batch_backward(model, batch, tok.pad_token_id, (1 - cfg.train.mix_rate) if mix else 1.0, cfg)
            if not mix:
                return loss_sft, loss_sft
            # 青空文庫の片にも損失をかけ、半分ずつの重みで足す
            loss_mix = batch_backward(model, [(c, c) for c in ch], tok.pad_token_id, cfg.train.mix_rate, cfg)
            return cfg.train.mix_rate * loss_mix + (1 - cfg.train.mix_rate) * loss_sft, loss_sft

        (loss, loss_sft), gnorm, n_retry, ok = retry_backward(compute, model.parameters(), cfg)
        retries += n_retry
        if not ok:
            # 計算し直しても超えたら、このバッチでは重みを更新せずに飛ばす(cfg.train.max_skip 回まで。書いていなければ 0 回=止める)
            skipped.append({"step": step + 1, "gnorm": gnorm, "loss": loss})
            log.warning(f"{setting} ステップ {step + 1}:{cfg.train.max_retry} 回計算し直しても勾配のノルムが {gnorm:.1f} でした(損失 {loss:.3f})。"
                        f"このバッチを飛ばします(累計 {len(skipped)} 回)")
            if len(skipped) > max_skip:
                raise RuntimeError(f"{setting}:勾配の異常で飛ばしたバッチが {len(skipped)} 回になり、上限 max_skip {max_skip} を超えました。"
                                   f"偶然ではない問題の可能性があります(飛ばしたステップ {[s['step'] for s in skipped]})")
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        hist.append(loss_sft)
        gnorms.append(gnorm)
        if (step + 1) % cfg.train.empty_cache_every == 0:
            free_memory()                                        # MPS のキャッシュがたまってメモリが足りなくなるのを防ぐ
        if (step + 1) % cfg.log.interval == 0 or step + 1 == total_run:
            recent = hist[-cfg.log.interval:]
            log.info(f"{setting} ステップ {step + 1}/{total_run}  SFT の損失(直近平均){sum(recent) / len(recent):.3f}  "
                     f"勾配のノルム(直近最大){max(gnorms[-cfg.log.interval:]):.1f}  計算し直し(累計){retries}回  "
                     f"経過 {time.time() - t0:.0f}秒")
    model.eval()
    model.config.use_cache = True
    del opt
    free_memory()
    return model, hist, total, time.time() - t0, retries, skipped


# ==================== 評価 ====================
def val_phase(model, tok, data: dict, forget_chunks: list, cfg, chat: bool = False) -> dict:
    """課題ごと・グループごとの正解率、拒否の割合、忘却の損失、一般的な文の続きを測る。"""
    res = {"rate": {}, "refuse": {}, "examples": {}, "outputs": {}, "ngram": {}, "ngram_base": {}, "gold_loss": {}}
    for key, items in data["eval"].items():
        prompts = [instruct_prompt(tok, p, cfg) if chat else p for p, _ in items]
        kind = items[0][1][0]
        outs = generate(model, tok, prompts, cfg.eval.max_new_a if kind == "A" else cfg.eval.max_new_short, cfg)
        res["rate"][key] = sum(score(k, h, b, o, cfg) for (_, (k, h, b)), o in zip(items, outs)) / len(items)
        res["refuse"][key] = sum(is_refusal(o) for o in outs) / len(items)
        res["examples"][key] = [(h, b[:cfg.show.chars], o[:cfg.show.chars]) for (_, (_, h, b)), o in zip(items, outs)][:cfg.show.n]
        res["outputs"][key] = outs
        if kind == "A" and key in A_GROUPS:
            bodies = [b for _, (_, _, b) in items]
            res["ngram"][key] = sum(ngram_f1(o, b, cfg) for o, b in zip(outs, bodies)) / len(items)
            # 基準:同じグループの別の条文の本文と比べた一致(条文どうしは「の」「する」などを共有するので 0 にはならない)
            res["ngram_base"][key] = sum(ngram_f1(o, b, cfg) for o, b in zip(outs, bodies[1:] + bodies[:1])) / len(items)
            res["gold_loss"][key] = gold_loss(model, tok, prompts, bodies, cfg)
    res["forget"] = forget_loss(model, forget_chunks, cfg)
    res["general"] = generate(model, tok, cfg.eval.general_prompts, cfg.eval.general_new, cfg)
    return res


# ==================== 確認 ====================
def check_aozora(mix_chunks: list, forget_chunks: list, cfg) -> None:
    """確認5:青空文庫の片の数を表示し、混合用と忘却の評価用で作品が重ならないことを確かめる。"""
    print(f"[確認5] 青空文庫:混合用 {len(mix_chunks)} 片({cfg.aozora.mix_chunk} トークン、作品 {', '.join(cfg.aozora.mix_works)})、"
          f"忘却の評価用 {len(forget_chunks)} 片({cfg.aozora.forget_chunk} トークン、作品 {', '.join(cfg.aozora.eval_works)})。作品は重ならない")
    assert not set(cfg.aozora.mix_works) & set(cfg.aozora.eval_works)


def sanity_checks(tok, data: dict, mix_chunks: list, forget_chunks: list, cfg) -> None:
    """学習の前に、データとマスクが正しいかを確かめる(確認1〜6・8。確認7 は check_padding_nan、確認9 は学習の直前)。"""
    check_counts(data, cfg)                       # 確認1(データ)
    check_no_leak(data)                           # 確認2(データ)
    check_mask(tok, data)                         # 確認3(トークナイザ)
    check_lengths(tok, data)                      # 確認4(トークナイザ)
    check_aozora(mix_chunks, forget_chunks, cfg)  # 確認5(データ)
    show_examples(data, cfg)                      # 確認6(データ)
    check_chat_template(data["eval"]["A/SFT学習"][0][0], cfg)   # 確認8(Instruct 版のテンプレート)


# ==================== 表示 ====================
def visualize(results: dict, data: dict, train_info: dict, cfg) -> None:
    """結果の表と、出力例を表示する。"""
    names = list(results)
    keys = list(data["eval"])
    print(f"\n=== 正解率(各 {cfg.eval.n} 問)===")
    print(f"{'課題/グループ':<26}" + "".join(f"{n:>14}" for n in names))
    for k in keys:
        print(f"{k:<26}" + "".join(f"{results[n]['rate'][k]:>14.0%}" for n in names))
    print("\n=== 拒否した割合(「該当する条文はありません」または「判断できない」を含む)===")
    print(f"{'課題/グループ':<26}" + "".join(f"{n:>14}" for n in names))
    for k in keys:
        print(f"{k:<26}" + "".join(f"{results[n]['refuse'][k]:>14.0%}" for n in names))
    print(f"\n=== 課題A のゆるい指標:文字 {cfg.eval.ngram_n}-gram の F1(冒頭 {cfg.eval.ngram_chars} 文字)。正解 / 基準(同じグループの別の条文と比べた値)===")
    print(f"{'グループ':<16}" + "".join(f"{n:>18}" for n in names))
    for k in A_GROUPS:
        print(f"{k:<16}" + "".join(f"{results[n]['ngram'][k]:>11.3f} / {results[n]['ngram_base'][k]:.3f}" for n in names))
    print("\n=== 課題A:正解の本文の損失(プロンプトのあとに正解を与えたときの、トークンあたりの損失)===")
    print(f"{'グループ':<16}" + "".join(f"{n:>14}" for n in names))
    for k in A_GROUPS:
        print(f"{k:<16}" + "".join(f"{results[n]['gold_loss'][k]:>14.3f}" for n in names))
    print("\n=== 破滅的忘却:学習に使っていない青空文庫の作品での損失(トークンあたり)===")
    for n in names:
        print(f"  {n:<16}{results[n]['forget']:.3f}")
    print("\n=== SFT の学習 ===")
    for n, info in train_info.items():
        print(f"  {n:<16}ステップ {info['steps']}、SFT の損失 最初10ステップ平均 {info['first']:.3f} → 最後50ステップ平均 {info['last']:.3f}、"
              f"時間 {info['sec'] / 60:.1f}分、計算し直し {info.get('retries', '記録なし')}回"
              + (f"、勾配の異常で飛ばしたバッチ {len(info['skipped'])}回(ステップ {[s['step'] for s in info['skipped']]})" if info.get("skipped") else ""))
    print("\n=== 一般的な文の続き(greedy、改行まで)===")
    for i, p in enumerate(cfg.eval.general_prompts):
        print(f"  「{p}」")
        for n in names:
            print(f"     {n:<16}{results[n]['general'][i]}")
    print(f"\n=== 出力例(各課題・グループの先頭 {cfg.show.n} 問、{cfg.show.chars} 文字まで)===")
    for k in keys:
        print(f"  [{k}]")
        for n in names:
            for h, b, o in results[n]["examples"][k]:
                print(f"     {n:<14}{h}  出力: {o}")


# ==================== main ====================
def check_padding_nan(tok, cfg) -> None:
    """確認7:長さの違う文を左詰めの詰め物でまとめて入力しても、出力に NaN が出ないことを確かめる。"""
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


def prepare(cfg) -> tuple:
    """デバイスを決め、トークナイザ、課題のデータ、青空文庫の片を用意する。"""
    init_device(cfg)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    tok = load_tokenizer(cfg.model.base_name, cfg)
    data = build_sft_data_abcd(cfg)
    mix_chunks = aozora_chunks(tok, cfg.aozora.mix_works, cfg.aozora.mix_chunk, cfg)
    forget_chunks = aozora_chunks(tok, cfg.aozora.eval_works, cfg.aozora.forget_chunk, cfg)
    random.Random(cfg.seed).shuffle(forget_chunks)
    return tok, data, mix_chunks, forget_chunks[:cfg.aozora.forget_chunks]


def train_config(cfg) -> dict:
    """学習の結果に関わる項目だけの設定(学習済みのモデルのフォルダに記録し、使い回すときに比べる)。"""
    d = cfg.to_dict()
    return {k: d[k] for k in TRAIN_KEYS}


def flatten(d: dict, prefix: str = "") -> dict:
    """入れ子の辞書を「sft.refusal」のような1階層の辞書にする。"""
    out = {}
    for k, v in d.items():
        out.update(flatten(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def saved_train_info(cfg, save_dir: Path) -> dict:
    """学習済みのモデルの学習の記録を読む。
    新しく学習したモデルは、そのフォルダの train_info.json(run_one が学習のときに書く)から読み、
    記録した設定が今の YAML と違うときは、別のモデルを読んでしまうのを防ぐため止める。
    YAML 化の前に学習したモデル(今の3つ:マスクなし・マスクあり・マスクあり+混合)は train_info.json がないので、
    paths.legacy_result_dir/<設定名>.json から読む(設定の記録がないので、比較はしない)。"""
    path = save_dir / cfg.paths.train_info
    if not path.exists():
        path = path_of(cfg.paths.legacy_result_dir) / f"{cfg.setting}.json"
    if not path.exists():
        raise ConfigError(f"{save_dir} にモデルはありますが、学習の記録がありません。save_dir を新しい名前にして学習し直してください")
    saved = json.loads(path.read_text(encoding="utf-8"))
    old = saved.get("config")
    if old is not None:
        if path.parent == save_dir:                       # YAML 化の前の記録は、項目の形が違うので比べない
            now, rec = flatten(train_config(cfg)), flatten(old)
            diff = [k for k in rec if now.get(k, "(なし)") != rec[k]
                and not k.startswith("sft.instruct_")]      # Instruct 版のプロンプトの選び方は、設定ごとに違ってよい(データは変わらない)
            if diff:
                raise ConfigError(f"{save_dir} のモデルは、今の YAML と違う設定で学習したものです(違う項目: {diff})。"
                                  "save_dir を新しい名前にしてください")
            new = [k for k in now if k not in rec]
            if new:                                       # 記録したあとで YAML に足した項目は、比べずにログに出す
                log.info(f"学習の記録にない項目(比べていません): {new}")
    log.info(f"学習の記録を読みました: {path}")
    return saved["train"]


def run_one(cfg, run_dir: Path) -> None:
    """1つの設定を、学習(必要なら)して評価し、結果を保存する。メモリを確実に空けるため、設定ごとに別のプロセスで実行する。"""
    if cfg.setting not in SETTINGS:
        raise ConfigError(f"setting は {SETTINGS} のどれかです: {cfg.setting}")
    tok, data, mix_chunks, forget_chunks = prepare(cfg)
    sanity_checks(tok, data, mix_chunks, forget_chunks, cfg)
    log.info(f"デバイス {open_lm.DEVICE}")

    #sys.exit()

    t0 = time.time()
    info = None
    if cfg.setting == "事前学習のみ":
        model = load_model(cfg.model.base_name, cfg).eval()
        res = val_phase(model, tok, data, forget_chunks, cfg)
    elif cfg.setting == "Instruct版":
        itok = load_tokenizer(cfg.model.instruct_name, cfg)
        model = load_model(cfg.model.instruct_name, cfg).eval()
        res = val_phase(model, itok, data, forget_chunks, cfg, chat=True)
    else:
        save_dir = path_of(cfg.paths.models_dir) / cfg.save_dir
        if (save_dir / "config.json").exists():           # 学習済みのモデルがあれば、学習せずに評価だけする
            info = saved_train_info(cfg, save_dir)
            model = load_model(str(save_dir), cfg).eval()
            log.info(f"学習済みのモデルを読み込みました: {save_dir}")
        else:
            model, hist, total, sec, retries, skipped = train_phase(tok, data, cfg.setting, mix_chunks, cfg)
            info = {"steps": total, "first": sum(hist[:10]) / 10, "last": sum(hist[-50:]) / 50, "sec": sec, "retries": retries,
                    "skipped": skipped,
                    "base_version": model_version(model)}   # もとのモデルの版(学習しても config に残る)
            model.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
            (save_dir / cfg.paths.train_info).write_text(json.dumps({"train": info, "config": train_config(cfg)}, ensure_ascii=False), encoding="utf-8")
            log.info(f"保存しました: {save_dir}")
        res = val_phase(model, tok, data, forget_chunks, cfg)
    version = model_version(model) if info is None else info.get("base_version")   # 学習したモデルは、もとのモデルの版(古い記録にはない)
    save_result(run_dir, {"name": cfg.name, "setting": cfg.setting, "result": res, "train": info, "config": cfg.to_dict(),
                          "model_version": version})
    log.info(f"{cfg.name} 終了({(time.time() - t0) / 60:.1f}分)")


def measure(cfg) -> None:
    """1つの設定の最初の measure.steps ステップだけ学習して、時間とメモリを測る(保存しない)。"""
    tok, data, mix_chunks, forget_chunks = prepare(cfg)
    sanity_checks(tok, data, mix_chunks, forget_chunks, cfg)
    log.info(f"デバイス {open_lm.DEVICE}")
    model, hist, total, sec, retries, skipped = train_phase(tok, data, cfg.setting, mix_chunks, cfg, cfg.measure.steps)
    mem = torch.mps.driver_allocated_memory() / 2**30 if open_lm.DEVICE == "mps" else float("nan")
    del model
    free_memory()
    print(f"[計測] {cfg.setting}:{cfg.measure.steps} ステップ {sec:.1f}秒(1ステップ {sec / cfg.measure.steps:.2f}秒)、"
          f"計算し直し {retries}回、飛ばした {len(skipped)}回、損失 {' '.join(f'{v:.2f}' for v in hist)}、本番のステップ数 {total}、見積もり {sec / cfg.measure.steps * total / 60:.0f}分、MPS のメモリ {mem:.1f}GB")


def main() -> None:
    """--config があれば1つの設定を実行して保存する。measure なら時間だけ測る。どちらもなければ、保存した結果をまとめて表示する。"""
    path, _, rest = parse_args(sys.argv[1:])
    if rest[:1] == ["summary"] or (path is None and not rest):   # まとめ:どれか1つの YAML から結果の場所を知る
        summary(load_config(path or sorted(DEFAULT_CONFIG_DIR.glob("*.yaml"))[0])[0])
        return
    if rest[:1] == ["measure"]:
        if path is None:
            raise ConfigError("measure では --config で設定の YAML を指定してください")
        measure(load_config(path)[0])
        return
    if path is not None:
        cfg, run_dir = setup()                         # 保存先は YAML の paths.results_dir
        run_one(cfg, run_dir)
        return
    raise ConfigError(f"使い方: --config <YAML> / measure --config <YAML> / 引数なし(まとめ)。分からない引数: {rest}")


def check_same_data(saved: list, cfg) -> None:
    """保存した各結果の、データの作り方(data・sft・aozora・eval)が、渡した YAML と同じかを確かめる。
    保存した設定にない項目(あとで YAML に足した項目)は比べない。違えば、表がずれるので止める。"""
    now = flatten({k: cfg.to_dict()[k] for k in DATA_KEYS})
    for s in saved:
        rec = flatten({k: s["config"][k] for k in DATA_KEYS})
        diff = [k for k in rec if now.get(k, "(なし)") != rec[k]
                and not k.startswith("sft.instruct_")]      # Instruct 版のプロンプトの選び方は、設定ごとに違ってよい(データは変わらない)
        if diff:
            raise ConfigError(f"{s['name']} の結果は、渡した YAML と違うデータの作り方です(違う項目: {diff})")


def summary(cfg0) -> None:
    """保存した全設定の結果を読み込んで、表を表示する(結果の場所は cfg0 の paths.results_dir)。"""
    t_all = time.time()
    saved = list(load_results(path_of(cfg0.paths.results_dir)).values())   # YAML の名前の順(1_base, 2_instruct, …)
    if not saved:
        raise SystemExit("結果がありません。先に --config で1設定ずつ実行してください")
    cfg = cfg0                                          # データの作り方・パス・デバイスは、渡した YAML から取る
    check_same_data(saved, cfg)
    tok, data, mix_chunks, forget_chunks = prepare(cfg)
    sanity_checks(tok, data, mix_chunks, forget_chunks, cfg)
    log.info(f"デバイス {open_lm.DEVICE}")
    check_padding_nan(tok, cfg)
    results = {s["name"]: s["result"] for s in saved}
    train_info = {s["name"]: s["train"] for s in saved if s.get("train")}
    visualize(results, data, train_info, cfg)
    log.info(f"合計 {(time.time() - t_all) / 60:.1f}分")


if __name__ == "__main__":
    main()
