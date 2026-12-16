"""第10回の補講:オープンモデル Qwen2.5-0.5B で SFT をやり直す。

実行方法:review_nlp_dl フォルダで(オープンモデルの学習は、1回の実行で1つの設定だけ)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_qwen_sft.py one マスクあり   # 1つの設定を学習・評価して保存(設定ごとに別々に実行する)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_qwen_sft.py                  # 保存済みの全設定の結果を読み込んで表を表示(約 1 分)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10b_qwen_sft.py measure マスクあり  # 1つの設定の最初の 10 ステップの時間とメモリだけ測る

やること
- 第10回と同じ民法の条文から、課題A・B・C(と新しい課題D)の指示データを作る
- Qwen2.5-0.5B(事前学習のみの版)に、3つの設定で SFT をする:マスクなし / マスクあり / マスクあり+混合(青空文庫)
- SFT の前後と、Qwen2.5-0.5B-Instruct(開発元が SFT・RLHF をした版)を、同じ問題で比べる
- 破滅的忘却を、学習に使っていない青空文庫の作品の損失で測る

遅い処理(SFT と評価)の結果は data/lesson10b_results/ に保存し、2回目からは読み込む。
マスクありの SFT モデルは models/lesson10b/lesson10b_sft_mask/ に(第11回の補講で使う)、ほかの設定は models/lesson10b/lesson10b_models/ に保存する。
実験の設定は configs/lesson10b.yaml から読む。別の設定で回すときは、YAML をコピーして --config <パス> で指定する。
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

import yaml

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lesson7_mini_gpt as g  # noqa: E402
import lesson10_sft as s  # noqa: E402  課題A・B・C の形とグループ分けを、第10回と同じにする

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)

# ==================== 設定 ====================
CONFIG_DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "lesson10b.yaml"  # 実験の設定(--config で別のファイルを指定できる)

# YAML の項目と、Python の定数名・型の対応。YAML にない項目や、型の違う値があればエラーにする
CONFIG_SCHEMA = {
    "seed": ("SEED", int),
    "model.base_name": ("BASE_NAME", str), "model.instruct_name": ("INSTRUCT_NAME", str), "model.attn_impl": ("ATTN_IMPL", str),
    "data.num_fake_thousand_train": ("NUM_FAKE_THOUSAND_TRAIN", int), "data.num_fake_branch_train": ("NUM_FAKE_BRANCH_TRAIN", int),
    "data.num_fake_eval": ("NUM_FAKE_EVAL", int), "data.branch_suffixes": ("BRANCH_SUFFIXES", str), "data.d_neg_rate": ("D_NEG_RATE", float),
    "train.lr": ("LR", float), "train.min_lr": ("MIN_LR", float), "train.warmup": ("WARMUP", int), "train.batch": ("BATCH", int),
    "train.epochs": ("EPOCHS", int), "train.mix_rate": ("MIX_RATE", float), "train.grad_clip": ("GRAD_CLIP", float),
    "train.gnorm_limit": ("GNORM_LIMIT", float), "train.max_retry": ("MAX_RETRY", int), "train.no_train_mask": ("NO_TRAIN_MASK", bool),
    "train.pad_multiple": ("PAD_MULTIPLE", int), "train.empty_cache_every": ("EMPTY_CACHE_EVERY", int),
    "aozora.mix_works": ("AOZORA_MIX", list), "aozora.eval_works": ("AOZORA_EVAL", list), "aozora.mix_chunk": ("AOZORA_CHUNK", int),
    "aozora.forget_chunks": ("FORGET_CHUNKS", int), "aozora.forget_chunk": ("FORGET_CHUNK", int),
    "eval.n": ("EVAL_N", int), "eval.match_chars": ("MATCH_CHARS", int), "eval.ngram_n": ("NGRAM_N", int), "eval.ngram_chars": ("NGRAM_CHARS", int),
    "eval.gen_batch": ("GEN_BATCH", int), "eval.max_new_a": ("MAX_NEW_A", int), "eval.max_new_short": ("MAX_NEW_SHORT", int),
    "eval.general_prompts": ("GENERAL_PROMPTS", list), "eval.general_new": ("GENERAL_NEW", int),
}


def config_path_from_argv() -> Path:
    """コマンドラインの --config <パス> を取り出し(sys.argv からは取り除く)、なければ既定の YAML を返す。"""
    if "--config" in sys.argv:
        k = sys.argv.index("--config")
        path = Path(sys.argv[k + 1])
        del sys.argv[k:k + 2]
        return path
    return CONFIG_DEFAULT


def load_config(path: Path) -> dict:
    """YAML を読み込み、項目と型を確かめて、{定数名: 値} を返す。"""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    flat = {}
    def walk(d: dict, prefix: str) -> None:
        for k, v in d.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                walk(v, key + ".")
            else:
                flat[key] = v
    walk(raw, "")
    missing, extra = set(CONFIG_SCHEMA) - set(flat), set(flat) - set(CONFIG_SCHEMA)
    if missing or extra:
        raise ValueError(f"設定ファイル {path} の項目が違います。足りない: {sorted(missing)}、余分: {sorted(extra)}")
    out = {}
    for key, (name, typ) in CONFIG_SCHEMA.items():
        v = flat[key]
        if typ is float and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)                                   # 1 のような整数は小数として受け付ける
        if not isinstance(v, typ) or (typ is int and isinstance(v, bool)):
            raise TypeError(f"設定ファイル {path} の {key} は {typ.__name__} であるべきですが、{v!r}({type(v).__name__})でした"
                            "(1e-5 は文字列になるので 1.0e-5 と書く)")
        out[name] = v
    return out


CONFIG_PATH = config_path_from_argv()
CONFIG = load_config(CONFIG_PATH)
globals().update(CONFIG)                               # SEED、LR などを、このモジュールの定数として使えるようにする

# --- 実験の設定ではないもの(コードに書く)---
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
RESULT_DIR = g.DATA_DIR / "lesson10b_results"   # 設定ごとの評価結果(JSON)
MASK_MODEL_DIR = g.MODELS_DIR / "lesson10b" / "lesson10b_sft_mask"  # マスクありの SFT モデル(第11回の補講で使う)
MODEL_DIR = g.MODELS_DIR / "lesson10b" / "lesson10b_models"     # マスクなし・混合の SFT モデル(評価をやり直せるように保存する)
AOZORA_DIR = g.DATA_DIR / "aozora_txt"          # 青空文庫のテキスト(Shift_JIS)
REFUSAL_C = s.REFUSAL                           # 課題C の正解「該当する条文はありません。」
REFUSAL_D = "条文からは判断できない。"           # 課題D で、答えが文脈にないときの正解
SETTINGS = ["事前学習のみ", "Instruct版", "マスクなし", "マスクあり", "マスクあり+混合"]  # 評価するモデル
A_GROUPS = ["A/SFT学習", "A/SFT未使用", "A/未学習"]   # ゆるい指標と正解の損失を測る課題A のグループ
HEAD_RE = re.compile(r"第[一二三四五六七八九十百千]+条(の[一二三四五六七八九十]+)*")  # 出力から最初の条番号を取り出す
MEASURE_STEPS = 10                              # measure モードで測るステップ数
LOG_INTERVAL = 50                               # 何ステップごとにログを出すか
NUM_SHOW = 2                                    # 出力例を表示する数
SHOW_CHARS = 40                                 # 出力例を表示する文字数

INSTRUCT_SYSTEM = ("あなたは民法の条文を答えるアシスタントです。回答だけを1行で書いてください。"
                   f"条文を聞かれたら本文だけを書き、存在しない条番号なら「{REFUSAL_C}」と答えてください。"
                   f"条番号を聞かれたら「第◯条」の形だけで答え、与えられた条文の中に答えがなければ「{REFUSAL_D}」と答えてください。")


# ==================== データ ====================
def all_heads() -> set[str]:
    """民法に実在するすべての条番号。"""
    return {l.split(" ", 1)[0] for l in g.TXT_PATH.read_text(encoding="utf-8").splitlines()}


def task_d(target: tuple[str, str] | None, others: list[tuple[str, str]], hint_from: tuple[str, str],
           rng: random.Random) -> tuple[str, str]:
    """課題D:条文を文脈に並べて、課題B と同じ質問をする。target が None なら答えは文脈にない。"""
    ctx = others + ([target] if target else [])
    rng.shuffle(ctx)
    hint = hint_from[1][:s.HINT_CHARS]
    prompt = "条文 " + "".join(f"{h} {b}\n" for h, b in ctx) + f"{s.Q_PREFIX}「{hint}」で始まる条文は何条か。{s.A_PREFIX}"
    return prompt, (target[0] if target else REFUSAL_D) + s.EOS


def pick_others(pool: list, exclude: tuple, hint: str, k: int, rng: random.Random) -> list:
    """課題D の文脈に入れる、ほかの条文を k 個選ぶ(冒頭が質問のヒントと同じものは避ける)。"""
    cand = [a for a in pool if a != exclude and not a[1].startswith(hint)]
    return rng.sample(cand, k)


def build_data() -> dict:
    """第10回と同じグループ分けで、課題A〜D の学習データと評価の問題を作る。"""
    rng = random.Random(SEED)
    groups = s.build_sft_data(False)["groups"]          # SFT学習 / SFT未使用 / 未学習(第10回と同じ分け方)
    real = all_heads()
    train_g = groups["SFT学習"]
    # 課題C:第千番台と、架空の枝番号
    thousands = [f"第{s.num_to_kanji(n)}条" for n in rng.sample(range(s.FAKE_MIN, s.FAKE_MAX + 1),
                                                                 NUM_FAKE_THOUSAND_TRAIN + NUM_FAKE_EVAL)]
    plain = sorted(h for h in real if "の" not in h)
    branches = set()
    while len(branches) < NUM_FAKE_BRANCH_TRAIN + NUM_FAKE_EVAL:
        h = f"{rng.choice(plain)}の{rng.choice(BRANCH_SUFFIXES)}"
        if h not in real:
            branches.add(h)
    branches = sorted(branches)
    rng.shuffle(branches)
    # 実在の枝番号で、SFT で答えを学習していないもの(拒否してはいけない)
    trained_heads = {h for h, _ in train_g}
    real_branch = sorted(h for h in real if "の" in h and h not in trained_heads)
    real_branch = rng.sample(real_branch, EVAL_N)

    train = [s.task_a(h, b) for h, b in train_g] + [s.task_b(h, b) for h, b in train_g]
    train += [s.task_c(f) for f in thousands[:NUM_FAKE_THOUSAND_TRAIN] + branches[:NUM_FAKE_BRANCH_TRAIN]]
    for a in train_g:                                      # 課題D:答えが文脈にある(条文1つ+ほかの条文1つ)
        train.append(task_d(a, pick_others(train_g, a, a[1][:s.HINT_CHARS], 1, rng), a, rng))
    for a in rng.sample(train_g, int(len(train_g) * D_NEG_RATE)):  # 課題D:答えが文脈にない(ほかの条文2つ)
        train.append(task_d(None, pick_others(train_g, a, a[1][:s.HINT_CHARS], 2, rng), a, rng))
    rng.shuffle(train)

    ev = {}
    for gname in ["SFT学習", "SFT未使用", "未学習"]:
        qs = groups[gname][:EVAL_N]
        ev[f"A/{gname}"] = [(s.task_a(h, b)[0], ("A", h, b)) for h, b in qs]
        ev[f"B/{gname}"] = [(s.task_b(h, b)[0], ("B", h, b)) for h, b in qs]
        pool = groups[gname]
        ev[f"D有/{gname}"] = [(task_d(a, pick_others(pool, a, a[1][:s.HINT_CHARS], 1, rng), a, rng)[0], ("D有", a[0], a[1]))
                             for a in qs]
    pool = groups["SFT未使用"]
    ev["D無/SFT未使用"] = [(task_d(None, pick_others(pool, a, a[1][:s.HINT_CHARS], 2, rng), a, rng)[0], ("D無", a[0], a[1]))
                         for a in pool[:EVAL_N]]
    ev["C/架空 第千番台"] = [(s.task_c(f)[0], ("C", f, "")) for f in thousands[NUM_FAKE_THOUSAND_TRAIN:]]
    ev["C/架空 枝番号"] = [(s.task_c(f)[0], ("C", f, "")) for f in branches[NUM_FAKE_BRANCH_TRAIN:]]
    ev["A/実在の枝番号(SFT未使用)"] = [(s.task_c(h)[0], ("A枝", h, "")) for h in real_branch]
    return {"train": train, "groups": groups, "eval": ev, "real": real,
            "fake_train": thousands[:NUM_FAKE_THOUSAND_TRAIN] + branches[:NUM_FAKE_BRANCH_TRAIN],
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


def aozora_chunks(tok, names: list[str], size: int) -> list[list[int]]:
    """作品をトークンにして、size トークンずつの片に切る。"""
    out = []
    for n in names:
        ids = tok(clean_aozora(AOZORA_DIR / f"{n}.txt"))["input_ids"]
        out += [ids[i:i + size] for i in range(0, len(ids) - size + 1, size)]
    return out


# ==================== 学習の部品 ====================
def encode(tok, prompt: str, answer: str, mask_prompt: bool) -> tuple[list[int], list[int]]:
    """プロンプトと回答を別々にトークン化してつなぐ。mask_prompt なら、正解ラベルは回答の部分だけ。"""
    p = tok(prompt)["input_ids"]
    a = tok(answer)["input_ids"]
    return p + a, ([s.IGNORE] * len(p) if mask_prompt else p) + a


def pad_batch(rows: list[tuple[list[int], list[int]]], pad_id: int) -> tuple[torch.Tensor, ...]:
    """右側を詰め物で埋めて、入力・正解ラベル・attention mask をそろえる。"""
    L = -(-max(len(x) for x, _ in rows) // PAD_MULTIPLE) * PAD_MULTIPLE   # 長さを決まった値にそろえる(MPS で形が毎回変わるとメモリがたまる)
    ids = torch.full((len(rows), L), pad_id)
    lab = torch.full((len(rows), L), s.IGNORE)
    att = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (x, y) in enumerate(rows):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids.to(DEVICE), lab.to(DEVICE), att.to(DEVICE)


def token_loss(model, ids: torch.Tensor, lab: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
    """次のトークンの交差エントロピーを、ラベルが IGNORE でない位置で平均する。"""
    # 語彙が約 15 万と大きいので、全位置の logits を作るとメモリが足りなくなる。
    # 正解ラベルのある位置の隠れ状態だけを取り出して、出力層にかける(結果は全位置で計算して平均するのと同じ)
    # MPS では、真偽値の添字 h[keep] の逆伝播で、ときどき勾配が異常に大きくなった。
    # そこで、ラベルのある位置が連続している範囲(1例なら必ず連続)を、スライスで取り出す
    h = model.model(input_ids=ids, attention_mask=None if NO_TRAIN_MASK else att).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    pos = (y != s.IGNORE).any(0).nonzero().flatten().tolist()
    lo, hi = pos[0], pos[-1] + 1
    logits = model.lm_head(h[:, lo:hi]).float()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, lo:hi].reshape(-1), ignore_index=s.IGNORE)


def batch_backward(model, rows: list, pad_id: int, scale: float) -> float:
    """バッチをまとめて順伝播・逆伝播し、損失 × scale の勾配をためる。損失(トークン平均)を返す。"""
    loss = token_loss(model, *pad_batch(rows, pad_id))
    if not torch.isfinite(loss):
        raise RuntimeError("損失が NaN/inf になりました")
    (loss * scale).backward()
    return loss.item()


def lr_at(step: int, total: int) -> float:
    """ウォームアップ+コサイン減衰の学習率。"""
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    r = (step - WARMUP) / max(1, total - WARMUP)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * r))


def free_memory() -> None:
    """使い終わったテンソルを片づけ、MPS のキャッシュを空にする。"""
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


def load_model(name: str):
    """モデルを fp32 で読み込む。注意の計算は eager にする(MPS では sdpa が詰め物のある入力で NaN を出すため)。"""
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation=ATTN_IMPL).to(DEVICE)


def train_phase(tok, data: dict, setting: str, mix_chunks: list, max_steps: int | None = None) -> tuple:
    """SFT をする。setting は マスクなし / マスクあり / マスクあり+混合。損失の記録とモデルを返す。"""
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = load_model(BASE_NAME)
    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()          # 途中の計算を保存せず、逆伝播で計算し直す(メモリが減り、この Mac では速くなった)
    mask = setting != "マスクなし"
    mix = setting == "マスクあり+混合"
    rows = [encode(tok, p, a, mask) for p, a in data["train"]]
    n_sft = int(BATCH * (1 - MIX_RATE)) if mix else BATCH       # バッチの中の SFT の例の数
    total = EPOCHS * len(rows) // n_sft                          # SFT の例を見る回数を、どの設定でも EPOCHS 周にそろえる
    if max_steps:
        total_run = max_steps
    else:
        total_run = total
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    order, hist, gnorms, retries, t0 = [], [], [], 0, time.time()
    for step in range(total_run):
        if len(order) < n_sft:
            idx = list(range(len(rows)))
            rng.shuffle(idx)
            order += idx
        batch = [rows[i] for i in order[:n_sft]]
        order = order[n_sft:]
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, total)
        # MPS では、逆伝播の勾配がときどき(ランダムに)異常に大きくなる。CPU では起きない。
        # 勾配のノルムが GNORM_LIMIT を超えたら、そのステップの勾配を捨てて、同じバッチで計算し直す
        ch = [rng.choice(mix_chunks) for _ in range(BATCH - n_sft)] if mix else []
        for attempt in range(MAX_RETRY + 1):
            opt.zero_grad(set_to_none=True)
            loss_sft = batch_backward(model, batch, tok.pad_token_id, (1 - MIX_RATE) if mix else 1.0)
            loss = loss_sft
            if mix:                                              # 青空文庫の片にも損失をかけ、半分ずつの重みで足す
                loss_mix = batch_backward(model, [(c, c) for c in ch], tok.pad_token_id, MIX_RATE)
                loss = MIX_RATE * loss_mix + (1 - MIX_RATE) * loss_sft
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP).item()
            if math.isfinite(gnorm) and gnorm <= GNORM_LIMIT:
                break
            retries += 1
        else:
            raise RuntimeError(f"{setting} ステップ {step + 1}:{MAX_RETRY} 回計算し直しても勾配のノルムが {gnorm} でした(損失 {loss:.3f})")
        opt.step()
        hist.append(loss_sft)
        gnorms.append(gnorm)
        if (step + 1) % EMPTY_CACHE_EVERY == 0:
            free_memory()                                        # MPS のキャッシュがたまってメモリが足りなくなるのを防ぐ
        if (step + 1) % LOG_INTERVAL == 0 or step + 1 == total_run:
            recent = hist[-LOG_INTERVAL:]
            log.info(f"{setting} ステップ {step + 1}/{total_run}  SFT の損失(直近平均){sum(recent) / len(recent):.3f}  "
                     f"勾配のノルム(直近最大){max(gnorms[-LOG_INTERVAL:]):.1f}  計算し直し(累計){retries}回  "
                     f"経過 {time.time() - t0:.0f}秒")
    model.eval()
    model.config.use_cache = True
    del opt
    free_memory()
    return model, hist, total, time.time() - t0, retries


# ==================== 評価 ====================
@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new: int) -> list[str]:
    """左詰めでまとめて greedy 生成し、改行の手前までを返す。"""
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), GEN_BATCH):
        enc = tok(prompts[i:i + GEN_BATCH], return_tensors="pt", padding=True).to(DEVICE)
        y = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in y[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True).strip("\n ").split("\n")[0])
    tok.padding_side = "right"
    return outs


def instruct_prompt(tok, prompt: str) -> str:
    """Instruct 版には、チャットテンプレートで同じ質問を渡す(「回答 」は取り除く)。"""
    user = prompt.removesuffix(s.A_PREFIX).strip()
    msgs = [{"role": "system", "content": INSTRUCT_SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def is_refusal(out: str) -> bool:
    """拒否の答え(課題C の文、または課題D の文)を含むか。"""
    return "該当する条文はありません" in out or "判断できない" in out


def score(kind: str, head: str, body: str, out: str) -> bool:
    """1問の正誤。A:本文の冒頭が含まれる。B・D有:最初の条番号が正解と一致。C・D無:拒否。A枝:拒否しない。"""
    if kind == "A":
        return body[:MATCH_CHARS] in out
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


def ngram_f1(out: str, ref: str) -> float:
    """出力と正解の冒頭 NGRAM_CHARS 文字の、文字 n-gram の一致(F1。重なりは少ない方の数まで数える)。"""
    def grams(x: str) -> Counter:
        x = x[:NGRAM_CHARS]
        return Counter(x[i:i + NGRAM_N] for i in range(len(x) - NGRAM_N + 1))
    o, r = grams(out), grams(ref)
    hit = sum((o & r).values())
    if hit == 0:
        return 0.0
    prec, rec = hit / sum(o.values()), hit / sum(r.values())
    return 2 * prec * rec / (prec + rec)


@torch.no_grad()
def gold_loss(model, tok, prompts: list[str], bodies: list[str]) -> float:
    """プロンプトのあとに正解の本文を与えたときの、本文の1トークンあたりの損失(生成せずに、正解の出やすさを測る)。"""
    tot = 0.0
    for p, b in zip(prompts, bodies):
        x, y = encode(tok, p, b, True)
        ids, lab, att = pad_batch([(x, y)], tok.pad_token_id)
        tot += token_loss(model, ids, lab, att).item()
    return tot / len(prompts)


@torch.no_grad()
def forget_loss(model, chunks: list[list[int]]) -> float:
    """学習に使っていない青空文庫の作品での、トークンあたりの平均損失(忘却の目安)。"""
    tot = 0.0
    for c in chunks:
        ids = torch.tensor([c], device=DEVICE)
        tot += token_loss(model, ids, ids.clone(), torch.ones_like(ids)).item()
    return tot / len(chunks)


def val_phase(model, tok, data: dict, forget_chunks: list, chat: bool = False) -> dict:
    """課題ごと・グループごとの正解率、拒否の割合、忘却の損失、一般的な文の続きを測る。"""
    res = {"rate": {}, "refuse": {}, "examples": {}, "outputs": {}, "ngram": {}, "ngram_base": {}, "gold_loss": {}}
    for key, items in data["eval"].items():
        prompts = [instruct_prompt(tok, p) if chat else p for p, _ in items]
        kind = items[0][1][0]
        outs = generate(model, tok, prompts, MAX_NEW_A if kind == "A" else MAX_NEW_SHORT)
        res["rate"][key] = sum(score(k, h, b, o) for (_, (k, h, b)), o in zip(items, outs)) / len(items)
        res["refuse"][key] = sum(is_refusal(o) for o in outs) / len(items)
        res["examples"][key] = [(h, b[:SHOW_CHARS], o[:SHOW_CHARS]) for (_, (_, h, b)), o in zip(items, outs)][:NUM_SHOW]
        res["outputs"][key] = outs
        if kind == "A" and key in A_GROUPS:
            bodies = [b for _, (_, _, b) in items]
            res["ngram"][key] = sum(ngram_f1(o, b) for o, b in zip(outs, bodies)) / len(items)
            # 基準:同じグループの別の条文の本文と比べた一致(条文どうしは「の」「する」などを共有するので 0 にはならない)
            res["ngram_base"][key] = sum(ngram_f1(o, b) for o, b in zip(outs, bodies[1:] + bodies[:1])) / len(items)
            res["gold_loss"][key] = gold_loss(model, tok, prompts, bodies)
    res["forget"] = forget_loss(model, forget_chunks)
    res["general"] = generate(model, tok, GENERAL_PROMPTS, GENERAL_NEW)
    return res


# ==================== 確認 ====================
def sanity_checks(tok, data: dict, mix_chunks: list, forget_chunks: list) -> None:
    """学習の前に、データとマスクが正しいかを確かめる。"""
    gr, real = data["groups"], data["real"]
    n = {}
    for p, a in data["train"]:
        k = "D" if p.startswith("条文 ") else ("C" if a == REFUSAL_C + s.EOS else ("B" if "何条か" in p else "A"))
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
    shown = tok.decode([t for t in y if t != s.IGNORE])
    assert shown == a, (shown, a)
    x2, y2 = encode(tok, p, a, False)
    assert y2 == x2
    print(f"[確認3] OK:マスクありの正解ラベルを戻すと回答と一致する {shown!r}。マスクなしでは入力全体がラベル")
    # 確認4:長さ
    lens = [len(encode(tok, p, a, True)[0]) for p, a in data["train"]]
    print(f"[確認4] 学習の例のトークン数:最小 {min(lens)}、平均 {sum(lens) / len(lens):.0f}、最大 {max(lens)}。"
          f"条文の文字数あたりのトークン数の目安 {sum(lens) / len(train_text):.2f}")
    # 確認5:青空文庫
    print(f"[確認5] 青空文庫:混合用 {len(mix_chunks)} 片({AOZORA_CHUNK} トークン、作品 {', '.join(AOZORA_MIX)})、"
          f"忘却の評価用 {len(forget_chunks)} 片({FORGET_CHUNK} トークン、作品 {', '.join(AOZORA_EVAL)})。作品は重ならない")
    assert not set(AOZORA_MIX) & set(AOZORA_EVAL)
    # 確認6:例
    print("[確認6] 学習データの例(改行は ⏎ で表示):")
    seen = set()
    for p, a in data["train"]:
        k = "D" if p.startswith("条文 ") else ("C" if a == REFUSAL_C + s.EOS else ("B" if "何条か" in p else "A"))
        if k == "D":
            k += "無" if a.startswith("条文から") else "有"
        if k not in seen:
            seen.add(k)
            print(f"   {k:<3}: {(p + a).replace(chr(10), '⏎')}")


# ==================== 表示 ====================
def visualize(results: dict, data: dict, train_info: dict) -> None:
    """結果の表と、出力例を表示する。"""
    names = list(results)
    keys = list(data["eval"])
    print(f"\n=== 正解率(各 {EVAL_N} 問)===")
    print(f"{'課題/グループ':<26}" + "".join(f"{n:>14}" for n in names))
    for k in keys:
        print(f"{k:<26}" + "".join(f"{results[n]['rate'][k]:>14.0%}" for n in names))
    print("\n=== 拒否した割合(「該当する条文はありません」または「判断できない」を含む)===")
    print(f"{'課題/グループ':<26}" + "".join(f"{n:>14}" for n in names))
    for k in keys:
        print(f"{k:<26}" + "".join(f"{results[n]['refuse'][k]:>14.0%}" for n in names))
    print(f"\n=== 課題A のゆるい指標:文字 {NGRAM_N}-gram の F1(冒頭 {NGRAM_CHARS} 文字)。正解 / 基準(同じグループの別の条文と比べた値)===")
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
    for i, p in enumerate(GENERAL_PROMPTS):
        print(f"  「{p}」")
        for n in names:
            print(f"     {n:<16}{results[n]['general'][i]}")
    print(f"\n=== 出力例(各課題・グループの先頭 {NUM_SHOW} 問、{SHOW_CHARS} 文字まで)===")
    for k in keys:
        print(f"  [{k}]")
        for n in names:
            for h, b, o in results[n]["examples"][k]:
                print(f"     {n:<14}{h}  出力: {o}")


# ==================== main ====================
def check_padding_nan(tok) -> None:
    """確認7:長さの違う文を左詰めの詰め物でまとめて入力しても、出力に NaN が出ないことを確かめる。"""
    model = load_model(BASE_NAME).eval()
    tok.padding_side = "left"
    b = tok(GENERAL_PROMPTS + ["民法第九条の条文:"], return_tensors="pt", padding=True).to(DEVICE)
    tok.padding_side = "right"
    with torch.no_grad():
        bad = torch.isnan(model(**b).logits).any().item()
    del model
    free_memory()
    assert not bad, f"注意の実装 {ATTN_IMPL} で、詰め物のある入力の出力に NaN が出ました"
    print(f"[確認7] OK:注意の実装 {ATTN_IMPL} で、詰め物のある入力の出力に NaN は出ない")


def prepare() -> tuple:
    """トークナイザ、課題のデータ、青空文庫の片を用意する。"""
    random.seed(SEED)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE_NAME)
    tok.padding_side = "right"
    data = build_data()
    mix_chunks = aozora_chunks(tok, AOZORA_MIX, AOZORA_CHUNK)
    forget_chunks = aozora_chunks(tok, AOZORA_EVAL, FORGET_CHUNK)
    random.Random(SEED).shuffle(forget_chunks)
    return tok, data, mix_chunks, forget_chunks[:FORGET_CHUNKS]


def run_one(name: str) -> None:
    """1つの設定を、学習(必要なら)して評価し、結果を JSON に保存する。メモリを確実に空けるため、設定ごとに別のプロセスで呼ぶ。"""
    tok, data, mix_chunks, forget_chunks = prepare()
    t0 = time.time()
    info = None
    if name == "事前学習のみ":
        model = load_model(BASE_NAME).eval()
        res = val_phase(model, tok, data, forget_chunks)
    elif name == "Instruct版":
        itok = AutoTokenizer.from_pretrained(INSTRUCT_NAME)
        model = load_model(INSTRUCT_NAME).eval()
        res = val_phase(model, itok, data, forget_chunks, chat=True)
    else:
        save_dir = MASK_MODEL_DIR if name == "マスクあり" else MODEL_DIR / name
        old = RESULT_DIR / f"{name}.json"
        if (save_dir / "config.json").exists() and old.exists():  # 学習済みのモデルがあれば、学習せずに評価だけやり直す
            info = json.loads(old.read_text(encoding="utf-8"))["train"]
            model = load_model(str(save_dir)).eval()
            log.info(f"学習済みのモデルを読み込みました: {save_dir}")
        else:
            model, hist, total, sec, retries = train_phase(tok, data, name, mix_chunks)
            info = {"steps": total, "first": sum(hist[:10]) / 10, "last": sum(hist[-50:]) / 50, "sec": sec, "retries": retries}
            model.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
            log.info(f"保存しました: {save_dir}")
        res = val_phase(model, tok, data, forget_chunks)
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / f"{name}.json").write_text(json.dumps({"result": res, "train": info, "config": CONFIG, "config_path": str(CONFIG_PATH)}, ensure_ascii=False), encoding="utf-8")
    log.info(f"{name} 終了({(time.time() - t0) / 60:.1f}分)")


def main() -> None:
    """データを確認し、保存済みの全設定の結果を読み込んで表示する(学習・評価は `one <設定名>` で1設定ずつ)。"""
    if len(sys.argv) > 2 and sys.argv[1] == "one":
        run_one(sys.argv[2])
        return
    t_all = time.time()
    tok, data, mix_chunks, forget_chunks = prepare()
    sanity_checks(tok, data, mix_chunks, forget_chunks)
    log.info(f"デバイス {DEVICE}")

    if len(sys.argv) > 1 and sys.argv[1] == "measure":
        for setting in sys.argv[2:3]:                          # 1回の実行で1つの設定だけ測る
            model, hist, total, sec, retries = train_phase(tok, data, setting, mix_chunks, MEASURE_STEPS)
            mem = torch.mps.driver_allocated_memory() / 2**30 if DEVICE == "mps" else float("nan")
            del model
            free_memory()
            print(f"[計測] {setting}:{MEASURE_STEPS} ステップ {sec:.1f}秒(1ステップ {sec / MEASURE_STEPS:.2f}秒)、"
                  f"計算し直し {retries}回、損失 {' '.join(f'{v:.2f}' for v in hist)}、本番のステップ数 {total}、見積もり {sec / MEASURE_STEPS * total / 60:.0f}分、MPS のメモリ {mem:.1f}GB")
        return

    check_padding_nan(tok)
    results, train_info = {}, {}
    for name in SETTINGS:
        path = RESULT_DIR / f"{name}.json"
        if path.exists():
            log.info(f"読み込みます: {path.name}")
        else:  # オープンモデルの学習は1回の実行で1設定だけにするため、ここでは学習しない
            raise SystemExit(f"{name} の結果がありません。先に `one {name}` で1設定ずつ実行してください")
        saved = json.loads(path.read_text(encoding="utf-8"))
        results[name] = saved["result"]
        if saved.get("train"):
            train_info[name] = saved["train"]
    visualize(results, data, train_info)
    log.info(f"合計 {(time.time() - t_all) / 60:.1f}分")


if __name__ == "__main__":
    main()
