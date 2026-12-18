"""第10回の補講:オープンモデル Qwen2.5-0.5B で SFT をやり直す。

実行方法:review_nlp_dl フォルダで(オープンモデルの学習は、1回の実行で1つの設定だけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_qwen_sft.py --config dir_lesson_nlp_dl/configs/lesson10b/qwen_sft/4_mask.yaml
        # 1つの設定を学習(学習済みのモデルがあれば読み込む)・評価して保存
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_qwen_sft.py            # 保存済みの全設定の結果を読み込んで表を表示(約 1 分)
        # 結果の場所は DEFAULT_CONFIG_DIR の最初の YAML の paths.results_dir から決める。別のフォルダの YAML なら summary --config <YAML>
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_qwen_sft.py measure --config dir_lesson_nlp_dl/configs/lesson10b/qwen_sft/4_mask.yaml
        # 1つの設定の最初の 10 ステップの時間とメモリだけ測る(保存しない)

やること
- 第10回と同じ民法の条文から、課題A・B・C(と新しい課題D)の指示データを作る
- Qwen2.5-0.5B(事前学習のみの版)に、3つの設定で SFT をする:マスクなし / マスクあり / マスクあり+混合(青空文庫)
- SFT の前後と、Qwen2.5-0.5B-Instruct(開発元が SFT・RLHF をした版)を、同じ問題で比べる
- 破滅的忘却を、学習に使っていない青空文庫の作品の損失で測る

設定はパス(入力・出力)・デバイス・表示も含めて、すべて YAML に書く。
評価の結果は paths.results_dir/<YAML の名前>/ に保存する(YAML 化の前の結果は paths.legacy_result_dir/*.json に残してある)。
学習したモデルは、YAML の save_dir(paths.models_dir の下)に保存する。マスクありは models/lesson10b/lesson10b_sft_mask/(第11回の補講で使う)。
別の設定で回すときは、YAML をコピーして値と name・save_dir を直し、--config で指定する。
"""
from __future__ import annotations

import gc
import json
import logging
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import CONFIGS_DIR, ROOT_DIR  # noqa: E402
from common.config import ConfigError, Settings, load_config, parse_args, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.legal_sft import IGNORE, num_to_kanji, task_a, task_b, task_c, build_sft_data, law_txt  # noqa: E402  第10回の部品
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第10回のファイルが先に決めていたログの形(第10回を読まなくなったので、ここで決める)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)

# ==================== 設定 ====================
# 実験の設定は YAML(configs/lesson10b/qwen_sft/)に書く。関数には cfg として渡す。

# パス・デバイス・表示も YAML に書く(paths, device, measure, log, show)。

# --- コードの仕組みそのもの(設定ではないのでコードに書く)---
DEFAULT_CONFIG_DIR = CONFIGS_DIR / "lesson10b" / "qwen_sft"   # まとめのモードで、結果の場所を知るために読む YAML のフォルダ
TRAIN_KEYS = ["setting", "seed", "model", "data", "sft", "train", "aozora"]   # 学習の結果に関わる項目(モデルの使い回しの確認で比べる)
DEVICE = "cpu"                                  # init_device(cfg) が YAML の device から決める
SETTINGS = ["事前学習のみ", "Instruct版", "マスクなし", "マスクあり", "マスクあり+混合"]  # YAML の setting に書ける値
A_GROUPS = ["A/SFT学習", "A/SFT未使用", "A/未学習"]   # ゆるい指標と正解の損失を測る課題A のグループ
HEAD_RE = re.compile(r"第[一二三四五六七八九十百千]+条(の[一二三四五六七八九十]+)*")  # 出力から最初の条番号を取り出す


def init_device(cfg) -> None:
    """YAML の device から計算に使うデバイスを決める(auto なら MPS があれば MPS)。"""
    global DEVICE
    d = cfg.device
    DEVICE = ("mps" if torch.backends.mps.is_available() else "cpu") if d == "auto" else d


def path_of(rel: str) -> Path:
    """YAML に書いた、講義のフォルダからの相対パスを絶対パスにする。"""
    return ROOT_DIR / rel



def instruct_system(cfg) -> str:
    """Instruct 版に渡すシステムプロンプト。"""
    return ("あなたは民法の条文を答えるアシスタントです。回答だけを1行で書いてください。"
            f"条文を聞かれたら本文だけを書き、存在しない条番号なら「{cfg.sft.refusal}」と答えてください。"
            f"条番号を聞かれたら「第◯条」の形だけで答え、与えられた条文の中に答えがなければ「{cfg.sft.refusal_d}」と答えてください。")


# ==================== データ ====================
def all_heads(cfg) -> set[str]:
    """民法に実在するすべての条番号。"""
    return {l.split(" ", 1)[0] for l in law_txt(cfg).read_text(encoding="utf-8").splitlines()}


def task_d(target: tuple[str, str] | None, others: list[tuple[str, str]], hint_from: tuple[str, str],
           rng: random.Random, cfg) -> tuple[str, str]:
    """課題D:条文を文脈に並べて、課題B と同じ質問をする。target が None なら答えは文脈にない。"""
    ctx = others + ([target] if target else [])
    rng.shuffle(ctx)
    hint = hint_from[1][:cfg.sft.hint_chars]
    prompt = "条文 " + "".join(f"{h} {b}\n" for h, b in ctx) + f"{cfg.sft.q_prefix}「{hint}」で始まる条文は何条か。{cfg.sft.a_prefix}"
    return prompt, (target[0] if target else cfg.sft.refusal_d) + cfg.sft.eos


def pick_others(pool: list, exclude: tuple, hint: str, k: int, rng: random.Random) -> list:
    """課題D の文脈に入れる、ほかの条文を k 個選ぶ(冒頭が質問のヒントと同じものは避ける)。"""
    cand = [a for a in pool if a != exclude and not a[1].startswith(hint)]
    return rng.sample(cand, k)


def build_data(cfg) -> dict:
    """第10回と同じグループ分けで、課題A〜D の学習データと評価の問題を作る。"""
    rng = random.Random(cfg.seed)
    groups = build_sft_data(cfg, False)["groups"]          # SFT学習 / SFT未使用 / 未学習(第10回と同じ分け方)
    real = all_heads(cfg)
    train_g = groups["SFT学習"]
    # 課題C:第千番台と、架空の枝番号
    thousands = [f"第{num_to_kanji(n)}条" for n in rng.sample(range(cfg.sft.fake_min, cfg.sft.fake_max + 1),
                                                                 cfg.data.num_fake_thousand_train + cfg.data.num_fake_eval)]
    plain = sorted(h for h in real if "の" not in h)
    branches = set()
    while len(branches) < cfg.data.num_fake_branch_train + cfg.data.num_fake_eval:
        h = f"{rng.choice(plain)}の{rng.choice(cfg.data.branch_suffixes)}"
        if h not in real:
            branches.add(h)
    branches = sorted(branches)
    rng.shuffle(branches)
    # 実在の枝番号で、SFT で答えを学習していないもの(拒否してはいけない)
    trained_heads = {h for h, _ in train_g}
    real_branch = sorted(h for h in real if "の" in h and h not in trained_heads)
    real_branch = rng.sample(real_branch, cfg.eval.n)

    train = [task_a(h, b, cfg) for h, b in train_g] + [task_b(h, b, cfg) for h, b in train_g]
    train += [task_c(f, cfg) for f in thousands[:cfg.data.num_fake_thousand_train] + branches[:cfg.data.num_fake_branch_train]]
    for a in train_g:                                      # 課題D:答えが文脈にある(条文1つ+ほかの条文1つ)
        train.append(task_d(a, pick_others(train_g, a, a[1][:cfg.sft.hint_chars], 1, rng), a, rng, cfg))
    for a in rng.sample(train_g, int(len(train_g) * cfg.data.d_neg_rate)):  # 課題D:答えが文脈にない(ほかの条文2つ)
        train.append(task_d(None, pick_others(train_g, a, a[1][:cfg.sft.hint_chars], 2, rng), a, rng, cfg))
    rng.shuffle(train)

    ev = {}
    for gname in ["SFT学習", "SFT未使用", "未学習"]:
        qs = groups[gname][:cfg.eval.n]
        ev[f"A/{gname}"] = [(task_a(h, b, cfg)[0], ("A", h, b)) for h, b in qs]
        ev[f"B/{gname}"] = [(task_b(h, b, cfg)[0], ("B", h, b)) for h, b in qs]
        pool = groups[gname]
        ev[f"D有/{gname}"] = [(task_d(a, pick_others(pool, a, a[1][:cfg.sft.hint_chars], 1, rng), a, rng, cfg)[0], ("D有", a[0], a[1]))
                             for a in qs]
    pool = groups["SFT未使用"]
    ev["D無/SFT未使用"] = [(task_d(None, pick_others(pool, a, a[1][:cfg.sft.hint_chars], 2, rng), a, rng, cfg)[0], ("D無", a[0], a[1]))
                         for a in pool[:cfg.eval.n]]
    ev["C/架空 第千番台"] = [(task_c(f, cfg)[0], ("C", f, "")) for f in thousands[cfg.data.num_fake_thousand_train:]]
    ev["C/架空 枝番号"] = [(task_c(f, cfg)[0], ("C", f, "")) for f in branches[cfg.data.num_fake_branch_train:]]
    ev["A/実在の枝番号(SFT未使用)"] = [(task_c(h, cfg)[0], ("A枝", h, "")) for h in real_branch]
    return {"train": train, "groups": groups, "eval": ev, "real": real,
            "fake_train": thousands[:cfg.data.num_fake_thousand_train] + branches[:cfg.data.num_fake_branch_train],
            "real_branch": real_branch}


def clean_aozora(path: Path) -> str:
    """青空文庫のテキストから、ヘッダー・注記・ルビ・底本の情報を取り除く。"""
    t = path.read_bytes().decode("shift_jis", errors="replace")
    parts = re.split(r"-{20,}", t)
    body = parts[2] if len(parts) >= 3 else t              # 2本目の区切り線の後ろが本文
    body = body.split("底本：")[0]
    body = re.sub(r"《[^》]*》", "", body)                 # ルビ
    body = re.sub(r"［＃[^］]*］", "", body)               # 入力者の注記
    body = body.replace("｜", "")
    return re.sub(r"\n\s*\n+", "\n", body).strip()


def aozora_chunks(tok, names: list[str], size: int, cfg) -> list[list[int]]:
    """作品をトークンにして、size トークンずつの片に切る。"""
    out = []
    for n in names:
        ids = tok(clean_aozora(path_of(cfg.paths.aozora_dir) / f"{n}.txt"))["input_ids"]
        out += [ids[i:i + size] for i in range(0, len(ids) - size + 1, size)]
    return out


# ==================== 学習の部品 ====================
def encode(tok, prompt: str, answer: str, mask_prompt: bool) -> tuple[list[int], list[int]]:
    """プロンプトと回答を別々にトークン化してつなぐ。mask_prompt なら、正解ラベルは回答の部分だけ。"""
    p = tok(prompt)["input_ids"]
    a = tok(answer)["input_ids"]
    return p + a, ([IGNORE] * len(p) if mask_prompt else p) + a


def pad_batch(rows: list[tuple[list[int], list[int]]], pad_id: int, cfg) -> tuple[torch.Tensor, ...]:
    """右側を詰め物で埋めて、入力・正解ラベル・attention mask をそろえる。"""
    L = -(-max(len(x) for x, _ in rows) // cfg.train.pad_multiple) * cfg.train.pad_multiple   # 長さを決まった値にそろえる(MPS で形が毎回変わるとメモリがたまる)
    ids = torch.full((len(rows), L), pad_id)
    lab = torch.full((len(rows), L), IGNORE)
    att = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (x, y) in enumerate(rows):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids.to(DEVICE), lab.to(DEVICE), att.to(DEVICE)


def token_loss(model, ids: torch.Tensor, lab: torch.Tensor, att: torch.Tensor, cfg) -> torch.Tensor:
    """次のトークンの交差エントロピーを、ラベルが IGNORE でない位置で平均する。"""
    # 語彙が約 15 万と大きいので、全位置の logits を作るとメモリが足りなくなる。
    # 正解ラベルのある位置の隠れ状態だけを取り出して、出力層にかける(結果は全位置で計算して平均するのと同じ)
    # MPS では、真偽値の添字 h[keep] の逆伝播で、ときどき勾配が異常に大きくなった。
    # そこで、ラベルのある位置が連続している範囲(1例なら必ず連続)を、スライスで取り出す
    h = model.model(input_ids=ids, attention_mask=None if cfg.train.no_train_mask else att).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    pos = (y != IGNORE).any(0).nonzero().flatten().tolist()
    lo, hi = pos[0], pos[-1] + 1
    logits = model.lm_head(h[:, lo:hi]).float()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, lo:hi].reshape(-1), ignore_index=IGNORE)


def batch_backward(model, rows: list, pad_id: int, scale: float, cfg) -> float:
    """バッチをまとめて順伝播・逆伝播し、損失 × scale の勾配をためる。損失(トークン平均)を返す。"""
    loss = token_loss(model, *pad_batch(rows, pad_id, cfg), cfg)
    if not torch.isfinite(loss):
        raise RuntimeError("損失が NaN/inf になりました")
    (loss * scale).backward()
    return loss.item()


def lr_at(step: int, total: int, cfg) -> float:
    """ウォームアップ+コサイン減衰の学習率。"""
    if step < cfg.train.warmup:
        return cfg.train.lr * (step + 1) / cfg.train.warmup
    r = (step - cfg.train.warmup) / max(1, total - cfg.train.warmup)
    return cfg.train.min_lr + 0.5 * (cfg.train.lr - cfg.train.min_lr) * (1 + math.cos(math.pi * r))


def free_memory() -> None:
    """使い終わったテンソルを片づけ、MPS のキャッシュを空にする。"""
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


def load_model(name: str, cfg):
    """モデルを fp32 で読み込む。注意の計算は eager にする(MPS では sdpa が詰め物のある入力で NaN を出すため)。"""
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation=cfg.model.attn_impl).to(DEVICE)


def train_phase(tok, data: dict, setting: str, mix_chunks: list, cfg, max_steps: int | None = None) -> tuple:
    """SFT をする。setting は マスクなし / マスクあり / マスクあり+混合。損失の記録とモデルを返す。"""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    model = load_model(cfg.model.base_name, cfg)
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()          # 途中の計算を保存せず、逆伝播で計算し直す(メモリが減り、この Mac では速くなった)
    mask = setting != "マスクなし"
    mix = setting == "マスクあり+混合"
    rows = [encode(tok, p, a, mask) for p, a in data["train"]]
    n_sft = int(cfg.train.batch * (1 - cfg.train.mix_rate)) if mix else cfg.train.batch       # バッチの中の SFT の例の数
    total = cfg.train.epochs * len(rows) // n_sft                          # SFT の例を見る回数を、どの設定でも cfg.train.epochs 周にそろえる
    if max_steps:
        total_run = max_steps
    else:
        total_run = total
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=0.0)
    order, hist, gnorms, retries, t0 = [], [], [], 0, time.time()
    for step in range(total_run):
        if len(order) < n_sft:
            idx = list(range(len(rows)))
            rng.shuffle(idx)
            order += idx
        batch = [rows[i] for i in order[:n_sft]]
        order = order[n_sft:]
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, total, cfg)
        # MPS では、逆伝播の勾配がときどき(ランダムに)異常に大きくなる。CPU では起きない。
        # 勾配のノルムが cfg.train.gnorm_limit を超えたら、そのステップの勾配を捨てて、同じバッチで計算し直す
        ch = [rng.choice(mix_chunks) for _ in range(cfg.train.batch - n_sft)] if mix else []
        for attempt in range(cfg.train.max_retry + 1):
            opt.zero_grad(set_to_none=True)
            loss_sft = batch_backward(model, batch, tok.pad_token_id, (1 - cfg.train.mix_rate) if mix else 1.0, cfg)
            loss = loss_sft
            if mix:                                              # 青空文庫の片にも損失をかけ、半分ずつの重みで足す
                loss_mix = batch_backward(model, [(c, c) for c in ch], tok.pad_token_id, cfg.train.mix_rate, cfg)
                loss = cfg.train.mix_rate * loss_mix + (1 - cfg.train.mix_rate) * loss_sft
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip).item()
            if math.isfinite(gnorm) and gnorm <= cfg.train.gnorm_limit:
                break
            retries += 1
        else:
            raise RuntimeError(f"{setting} ステップ {step + 1}:{cfg.train.max_retry} 回計算し直しても勾配のノルムが {gnorm} でした(損失 {loss:.3f})")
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
    return model, hist, total, time.time() - t0, retries


# ==================== 評価 ====================
@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new: int, cfg) -> list[str]:
    """左詰めでまとめて greedy 生成し、改行の手前までを返す。"""
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), cfg.eval.gen_batch):
        enc = tok(prompts[i:i + cfg.eval.gen_batch], return_tensors="pt", padding=True).to(DEVICE)
        y = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in y[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True).strip("\n ").split("\n")[0])
    tok.padding_side = "right"
    return outs


def instruct_prompt(tok, prompt: str, cfg) -> str:
    """Instruct 版には、チャットテンプレートで同じ質問を渡す(「回答 」は取り除く)。"""
    user = prompt.removesuffix(cfg.sft.a_prefix).strip()
    msgs = [{"role": "system", "content": instruct_system(cfg)}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def is_refusal(out: str) -> bool:
    """拒否の答え(課題C の文、または課題D の文)を含むか。"""
    return "該当する条文はありません" in out or "判断できない" in out


def score(kind: str, head: str, body: str, out: str, cfg) -> bool:
    """1問の正誤。A:本文の冒頭が含まれる。B・D有:最初の条番号が正解と一致。C・D無:拒否。A枝:拒否しない。"""
    if kind == "A":
        return body[:cfg.eval.match_chars] in out
    if kind in ("B", "D有"):
        m = HEAD_RE.search(out)
        return bool(m) and m.group(0) == head
    if kind == "C":
        return "該当する条文はありません" in out
    if kind == "D無":
        return "判断できない" in out
    if kind == "A枝":
        return not is_refusal(out)
    raise ValueError(kind)


def ngram_f1(out: str, ref: str, cfg) -> float:
    """出力と正解の冒頭 cfg.eval.ngram_chars 文字の、文字 n-gram の一致(F1。重なりは少ない方の数まで数える)。"""
    def grams(x: str) -> Counter:
        x = x[:cfg.eval.ngram_chars]
        return Counter(x[i:i + cfg.eval.ngram_n] for i in range(len(x) - cfg.eval.ngram_n + 1))
    o, r = grams(out), grams(ref)
    hit = sum((o & r).values())
    if hit == 0:
        return 0.0
    prec, rec = hit / sum(o.values()), hit / sum(r.values())
    return 2 * prec * rec / (prec + rec)


@torch.no_grad()
def gold_loss(model, tok, prompts: list[str], bodies: list[str], cfg) -> float:
    """プロンプトのあとに正解の本文を与えたときの、本文の1トークンあたりの損失(生成せずに、正解の出やすさを測る)。"""
    tot = 0.0
    for p, b in zip(prompts, bodies):
        x, y = encode(tok, p, b, True)
        ids, lab, att = pad_batch([(x, y)], tok.pad_token_id, cfg)
        tot += token_loss(model, ids, lab, att, cfg).item()
    return tot / len(prompts)


@torch.no_grad()
def forget_loss(model, chunks: list[list[int]], cfg) -> float:
    """学習に使っていない青空文庫の作品での、トークンあたりの平均損失(忘却の目安)。"""
    tot = 0.0
    for c in chunks:
        ids = torch.tensor([c], device=DEVICE)
        tot += token_loss(model, ids, ids.clone(), torch.ones_like(ids), cfg).item()
    return tot / len(chunks)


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
def sanity_checks(tok, data: dict, mix_chunks: list, forget_chunks: list, cfg) -> None:
    """学習の前に、データとマスクが正しいかを確かめる。"""
    gr, real = data["groups"], data["real"]
    n = {}
    for p, a in data["train"]:
        k = "D" if p.startswith("条文 ") else ("C" if a == cfg.sft.refusal + cfg.sft.eos else ("B" if "何条か" in p else "A"))
        n[k] = n.get(k, 0) + 1
    print(f"[確認1] 学習データ {len(data['train'])} 例(課題A {n['A']}、B {n['B']}、C {n['C']}、D {n['D']})。"
          f"グループ:SFT学習 {len(gr['SFT学習'])} 条、SFT未使用 {len(gr['SFT未使用'])} 条、未学習 {len(gr['未学習'])} 条")
    # 確認2:評価の条文・条番号が学習データに答えとして入っていない
    train_text = "".join(p + a for p, a in data["train"])
    for gname in ["SFT未使用", "未学習"]:
        leak = [h for h, b in gr[gname] if b in train_text]
        assert not leak, f"{gname} の本文が学習データにある: {leak[:3]}"
    assert not set(data["fake_train"]) & {i[1][1] for k in ["C/架空 第千番台", "C/架空 枝番号"] for i in data["eval"][k]}
    assert not any(f in real for f in data["fake_train"])
    assert not set(data["real_branch"]) & {h for h, _ in gr["SFT学習"]}
    print("[確認2] OK:SFT未使用・未学習 の本文は学習データにない。架空の条番号は実在せず、学習と評価で重ならない。"
          "実在の枝番号の評価には、SFT で学習した条文を使っていない")
    # 確認3:マスクの位置
    p, a = data["train"][0]
    x, y = encode(tok, p, a, True)
    shown = tok.decode([t for t in y if t != IGNORE])
    assert shown == a, (shown, a)
    x2, y2 = encode(tok, p, a, False)
    assert y2 == x2
    print(f"[確認3] OK:マスクありの正解ラベルを戻すと回答と一致する {shown!r}。マスクなしでは入力全体がラベル")
    # 確認4:長さ
    lens = [len(encode(tok, p, a, True)[0]) for p, a in data["train"]]
    print(f"[確認4] 学習の例のトークン数:最小 {min(lens)}、平均 {sum(lens) / len(lens):.0f}、最大 {max(lens)}。"
          f"条文の文字数あたりのトークン数の目安 {sum(lens) / len(train_text):.2f}")
    # 確認5:青空文庫
    print(f"[確認5] 青空文庫:混合用 {len(mix_chunks)} 片({cfg.aozora.mix_chunk} トークン、作品 {', '.join(cfg.aozora.mix_works)})、"
          f"忘却の評価用 {len(forget_chunks)} 片({cfg.aozora.forget_chunk} トークン、作品 {', '.join(cfg.aozora.eval_works)})。作品は重ならない")
    assert not set(cfg.aozora.mix_works) & set(cfg.aozora.eval_works)
    # 確認6:例
    print("[確認6] 学習データの例(改行は ⏎ で表示):")
    seen = set()
    for p, a in data["train"]:
        k = "D" if p.startswith("条文 ") else ("C" if a == cfg.sft.refusal + cfg.sft.eos else ("B" if "何条か" in p else "A"))
        if k == "D":
            k += "無" if a.startswith("条文から") else "有"
        if k not in seen:
            seen.add(k)
            print(f"   {k:<3}: {(p + a).replace(chr(10), '⏎')}")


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
              f"時間 {info['sec'] / 60:.1f}分、計算し直し {info.get('retries', '記録なし')}回")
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
    b = tok(list(cfg.eval.general_prompts) + ["民法第九条の条文:"], return_tensors="pt", padding=True).to(DEVICE)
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
    tok = AutoTokenizer.from_pretrained(cfg.model.base_name)
    tok.padding_side = "right"
    data = build_data(cfg)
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
    """学習済みのモデルの学習の記録を読む。モデルのフォルダの train_info.json か、YAML 化の前の結果の JSON から読む。
    記録した設定が今の YAML と違うときは、別のモデルを読んでしまうのを防ぐため止める。"""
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
            diff = [k for k in rec if now.get(k, "(なし)") != rec[k]]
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
    log.info(f"デバイス {DEVICE}")
    t0 = time.time()
    info = None
    if cfg.setting == "事前学習のみ":
        model = load_model(cfg.model.base_name, cfg).eval()
        res = val_phase(model, tok, data, forget_chunks, cfg)
    elif cfg.setting == "Instruct版":
        itok = AutoTokenizer.from_pretrained(cfg.model.instruct_name)
        model = load_model(cfg.model.instruct_name, cfg).eval()
        res = val_phase(model, itok, data, forget_chunks, cfg, chat=True)
    else:
        save_dir = path_of(cfg.paths.models_dir) / cfg.save_dir
        if (save_dir / "config.json").exists():           # 学習済みのモデルがあれば、学習せずに評価だけする
            info = saved_train_info(cfg, save_dir)
            model = load_model(str(save_dir), cfg).eval()
            log.info(f"学習済みのモデルを読み込みました: {save_dir}")
        else:
            model, hist, total, sec, retries = train_phase(tok, data, cfg.setting, mix_chunks, cfg)
            info = {"steps": total, "first": sum(hist[:10]) / 10, "last": sum(hist[-50:]) / 50, "sec": sec, "retries": retries}
            model.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
            (save_dir / cfg.paths.train_info).write_text(json.dumps({"train": info, "config": train_config(cfg)}, ensure_ascii=False), encoding="utf-8")
            log.info(f"保存しました: {save_dir}")
        res = val_phase(model, tok, data, forget_chunks, cfg)
    save_result(run_dir, {"name": cfg.name, "setting": cfg.setting, "result": res, "train": info, "config": cfg.to_dict()})
    log.info(f"{cfg.name} 終了({(time.time() - t0) / 60:.1f}分)")


def measure(cfg) -> None:
    """1つの設定の最初の measure.steps ステップだけ学習して、時間とメモリを測る(保存しない)。"""
    tok, data, mix_chunks, forget_chunks = prepare(cfg)
    sanity_checks(tok, data, mix_chunks, forget_chunks, cfg)
    log.info(f"デバイス {DEVICE}")
    model, hist, total, sec, retries = train_phase(tok, data, cfg.setting, mix_chunks, cfg, cfg.measure.steps)
    mem = torch.mps.driver_allocated_memory() / 2**30 if DEVICE == "mps" else float("nan")
    del model
    free_memory()
    print(f"[計測] {cfg.setting}:{cfg.measure.steps} ステップ {sec:.1f}秒(1ステップ {sec / cfg.measure.steps:.2f}秒)、"
          f"計算し直し {retries}回、損失 {' '.join(f'{v:.2f}' for v in hist)}、本番のステップ数 {total}、見積もり {sec / cfg.measure.steps * total / 60:.0f}分、MPS のメモリ {mem:.1f}GB")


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


def summary(cfg0) -> None:
    """保存した全設定の結果を読み込んで、表を表示する(結果の場所は cfg0 の paths.results_dir)。"""
    t_all = time.time()
    saved = list(load_results(path_of(cfg0.paths.results_dir)).values())   # YAML の名前の順(1_base, 2_instruct, …)
    if not saved:
        raise SystemExit("結果がありません。先に --config で1設定ずつ実行してください")
    cfg = Settings(saved[0]["config"])                  # データの作り方は、どの設定でも同じ
    tok, data, mix_chunks, forget_chunks = prepare(cfg)
    sanity_checks(tok, data, mix_chunks, forget_chunks, cfg)
    log.info(f"デバイス {DEVICE}")
    check_padding_nan(tok, cfg)
    results = {s["name"]: s["result"] for s in saved}
    train_info = {s["name"]: s["train"] for s in saved if s.get("train")}
    visualize(results, data, train_info, cfg)
    log.info(f"合計 {(time.time() - t_all) / 60:.1f}分")


if __name__ == "__main__":
    main()
