"""Hugging Face transformers のオープンモデル(Qwen2.5、llm-jp-3 など)を動かす部品(cfg 版)。

入っている部品(初出:補講10b lesson10b_open_lm_sft.py。2026-12-18 に common へ移した。
2026-12-21 にファイル名を qwen.py から変え、モデルによる違いを吸収する関数と、モデルの確認を足した):
  デバイス   DEVICE、init_device(YAML の device から決める。ほかの関数はこの DEVICE を使う)
  モデル     hub_opts、load_model、load_tokenizer、ensure_pad、model_version、free_memory
  モデルの違い adds_bos、tokenize_batch、chat_prompt(モデル名ではなく、トークナイザの実際の動きを調べて分ける)
  学習       encode、d_context_chars、pad_batch、token_loss、batch_backward、retry_backward、make_optimizer
  生成       generate、instruct_system、instruct_prompt
  確認       check_mask、check_lengths、check_padding_nan、check_chat_template、check_memory、check_context、
             check_d_context(モデルを替えたら必ず通す。
             手順は notes/model_switch_checklist.md)
  青空文庫   clean_aozora、aozora_chunks

使う項目:
  cfg.device, cfg.model.attn_impl, cfg.model.base_name, cfg.model.instruct_name,
  (書かなくてよい項目)cfg.model.dtype(なければ float32)、base_revision・instruct_revision(なければ最新)、trust_remote_code(なければ false)
  cfg.train.pad_multiple, cfg.train.no_train_mask, cfg.train.max_retry, gnorm_limit, grad_clip,
  cfg.eval.gen_batch, cfg.sft.refusal, refusal_d, q_prefix, a_prefix, instruct_drop_a_prefix, instruct_drop_q_prefix, cfg.paths.aozora_dir
DEVICE を読むときは、import した値ではなく open_lm.DEVICE と書く(init_device のあとで変わるため)。
"""
from __future__ import annotations

import gc
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.paths import path_of
from common.cfg.legal_sft import IGNORE

DEVICE = "cpu"                                  # init_device(cfg) が YAML の device から決める


def init_device(cfg) -> None:
    """YAML の device から計算に使うデバイスを決める(auto なら MPS があれば MPS)。"""
    global DEVICE
    d = cfg.device
    DEVICE = ("mps" if torch.backends.mps.is_available() else "cpu") if d == "auto" else d


def model_dtype(cfg) -> torch.dtype:
    """YAML の model.dtype(float32 / bfloat16 など)を返す。書いていなければ float32。"""
    return getattr(torch, cfg.model.to_dict().get("dtype", "float32"))


def hub_opts(name: str, cfg) -> dict:
    """from_pretrained に渡す、版(revision)と独自コードの許可(trust_remote_code)。
    版は、name が base_name なら base_revision、instruct_name なら instruct_revision(どちらもなければ最新)。
    学習済みのモデルのフォルダ(手元)は、版を渡さない。
    trust_remote_code はモデルの作者の Python をこの Mac で動かすので、ライセンスと同じく確かめてから true にする。"""
    m = cfg.model.to_dict()
    opts = {"trust_remote_code": m.get("trust_remote_code", False)}
    rev = {m["base_name"]: m.get("base_revision"), m["instruct_name"]: m.get("instruct_revision")}.get(name)
    if rev:
        opts["revision"] = rev
    return opts


def load_model(name: str, cfg):
    """モデルを model.dtype(既定 fp32)で読み込む。注意の計算は YAML の attn_impl(MPS では sdpa が詰め物のある入力で NaN を出すため eager)。"""
    return AutoModelForCausalLM.from_pretrained(name, dtype=model_dtype(cfg), attn_implementation=cfg.model.attn_impl,
                                                **hub_opts(name, cfg)).to(DEVICE)


def ensure_pad(tok) -> None:
    """詰め物のトークンがないトークナイザ(Llama 3 など)では、EOS を詰め物に使う。
    詰め物の位置は attention mask で見えなくし、正解ラベルも IGNORE にするので、EOS と同じ ID でも学習には効かない。"""
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token


def load_tokenizer(name: str, cfg):
    """トークナイザを読み、詰め物のトークンを用意して、右詰め(学習の形)にする。"""
    tok = AutoTokenizer.from_pretrained(name, **hub_opts(name, cfg))
    ensure_pad(tok)
    tok.padding_side = "right"
    return tok


def model_version(model) -> str | None:
    """Hugging Face から読んだモデルの版(コミットのハッシュ)。手元のフォルダから読んだときは None。"""
    return getattr(model.config, "_commit_hash", None)


def free_memory() -> None:
    """使い終わったテンソルを片づけ、MPS のキャッシュを空にする。"""
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()


# ==================== モデルによる違い ====================
def adds_bos(tok) -> bool:
    """トークナイザが、トークン化のたびに先頭に BOS をつけるか(llm-jp はつける、Qwen はつけない)。"""
    return bool(tok("")["input_ids"])


def tokenize_batch(tok, texts: list[str]):
    """まとめてトークン化して、詰め物をそろえたテンソルにする。
    token_type_ids は返さない(llm-jp のトークナイザは返すが、モデルの generate は受け取らずにエラーになる)。"""
    return tok(texts, return_tensors="pt", padding=True, return_token_type_ids=False).to(DEVICE)


def chat_prompt(tok, system: str, user: str) -> str:
    """チャットテンプレートで、システムの指示と質問を1つの文字列にする(最後に「答える番」の印をつける)。
    - テンプレートがシステムの文を決まった文に置き換える(llm-jp の Instruct 版)ときは、指示を質問の前にも書く
    - テンプレートがシステムの役割を受け付けない(Gemma など)ときは、指示を質問の前に書くだけにする
    - テンプレートが先頭に BOS の文字を書き、トークン化でももう1つ BOS がつくときは、文字の方を取る"""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        if system not in tok.apply_chat_template(msgs, tokenize=False):
            msgs = [msgs[0], {"role": "user", "content": system + "\n" + user}]   # 決まった文のシステムは残す
    except Exception:                                    # システムの役割を受け付けないテンプレート(Gemma など)はエラーを出す
        msgs = [{"role": "user", "content": system + "\n" + user}]
    #tokenize=False: トークンIDではなく、文字列で返す（後で自分でトークン化する、ログに出すなどのため）
    #add_generation_prompt=True:	最後に「アシスタントの番です」という印（ <|im_start|>assistant）を付ける。
    #これがないと、モデルは自分が答える番だとわからず、質問の続きを書いてしまうことがある
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if tok.bos_token and adds_bos(tok) and text.startswith(tok.bos_token):
        text = text[len(tok.bos_token):]
    return text


# ==================== 学習 ====================
def encode(tok, prompt: str, answer: str, mask_prompt: bool, ctx_chars: int = 0) -> tuple[list[int], list[int]]:
    """プロンプトと回答を別々にトークン化してつなぐ。mask_prompt なら、正解ラベルは回答の部分だけ。
    ctx_chars > 0 なら(マスクなしのとき)、プロンプトの先頭 ctx_chars 文字(課題D の文脈)の位置だけ正解ラベルを IGNORE にする。"""
    p = tok(prompt)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"]   # 回答の前に BOS をつけない(adds_bos のトークナイザでは、つくと回答の途中に BOS が入る)
    lab = [IGNORE] * len(p) if mask_prompt else list(p)
    if ctx_chars and not mask_prompt:
        c = tok(prompt[:ctx_chars])["input_ids"]             # 文脈だけをトークン化すると、プロンプト全体の先頭と同じになるはず
        assert p[:len(c)] == c, ("文脈の切れ目でトークンが変わる", prompt[:ctx_chars][-20:])
        lab[:len(c)] = [IGNORE] * len(c)
    return p + a, lab + a


def d_context_chars(prompt: str, q_prefix: str) -> int:
    """課題D のプロンプト(先頭が「条文 」)なら、文脈の部分(最後の「質問 」の行の前まで)の文字数を返す。ほかの課題は 0。"""
    if not prompt.startswith("条文 "):
        return 0
    return prompt.rfind("\n" + q_prefix) + 1


def pad_batch(rows: list[tuple[list[int], list[int]]], pad_id: int, cfg) -> tuple[torch.Tensor, ...]:
    """右側を詰め物で埋めて、入力・正解ラベル・attention mask をそろえる。"""

    """
    右詰めと左詰めの使い分け
    - 学習（この関数）： 右詰めです。前を全部見てから次を当てるので、詰め物は後ろにあれば邪魔になりません。
    - 生成（generate()）： 左詰めです。生成はプロンプトの最後のトークンの続きから始まるので、全員の最後がそろっている必要があります。
    右詰めにすると、短い例は詰め物の後ろに続きを書いてしまいます。
    """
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
    # 語彙が大きい(Qwen2.5 は約 15 万、llm-jp-3 は約 10 万)ので、全位置の logits を作るとメモリが足りなくなる。
    # 本体(get_decoder。Qwen・llm-jp・Llama では model.model)の隠れ状態のうち、正解ラベルのある位置だけを出力層にかける(結果は全位置で計算して平均するのと同じ)
    # MPS では、真偽値の添字 h[keep] の逆伝播で、ときどき勾配が異常に大きくなった。
    # そこで、ラベルのある位置が連続している範囲(1例なら必ず連続)を、スライスで取り出す
    h = model.get_decoder()(input_ids=ids, attention_mask=None if cfg.train.no_train_mask else att).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    pos = (y != IGNORE).any(0).nonzero().flatten().tolist()
    lo, hi = pos[0], pos[-1] + 1
    logits = model.get_output_embeddings()(h[:, lo:hi]).float()   # 出力層(Gemma2 の softcap のような出力層のあとの処理は入らない)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, lo:hi].reshape(-1), ignore_index=IGNORE)


def batch_backward(model, rows: list, pad_id: int, scale: float, cfg) -> float:
    """バッチをまとめて順伝播・逆伝播し、損失 × scale の勾配をためる。損失(トークン平均)を返す。"""
    loss = token_loss(model, *pad_batch(rows, pad_id, cfg), cfg)
    if not torch.isfinite(loss):
        raise RuntimeError("損失が NaN/inf になりました")
    (loss * scale).backward()
    return loss.item()


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new: int, cfg) -> list[str]:
    """左詰めでまとめて greedy 生成し、改行の手前までを返す。"""
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), cfg.eval.gen_batch):
        """
        return_tensors="pt"	PyTorchのテンソルで返す
        padding=True	その中で一番長い質問に合わせてパディングする
        
        enc は辞書のようなもので、2つのテンソルが入っています。
        キー	形	中身
        input_ids	(バッチ, 長さ)	トークンID（パディングの位置は pad のID）
        attention_mask	(バッチ, 長さ)	本物のトークンが1、パディングが0
        """
        enc = tokenize_batch(tok, prompts[i:i + cfg.eval.gen_batch])
        
        
        """
        **enc	辞書を展開して、input_ids=…, attention_mask=… として渡す
        max_new_tokens	新しく生成するトークンの最大数
        do_sample=False	greedy（貪欲）生成：毎回、確率が一番高いトークンを選ぶ。前の top-p のようなランダム性がないので、何度回しても同じ結果になり、評価に向いている
        pad_token_id	パディングに使うトークンのIDを明示する。指定しないと警告が出るモデルがある
        """
        y = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in y[:, enc["input_ids"].shape[1]:]:
            outs.append(tok.decode(row, skip_special_tokens=True).strip("\n ").split("\n")[0])
    tok.padding_side = "right"
    return outs


def instruct_system(cfg) -> str:
    """Instruct 版に渡すシステムプロンプト。
    cfg.sft.instruct_refusal_hint が false なら、拒否の言い方(「存在しない条番号なら…」「答えがなければ…」)の指示を除く
    (補講10b 応用3。書いていなければ true で、今までどおり)。"""
    if cfg.sft.to_dict().get("instruct_refusal_hint", True):
        return ("あなたは民法の条文を答えるアシスタントです。回答だけを1行で書いてください。"
                f"条文を聞かれたら本文だけを書き、存在しない条番号なら「{cfg.sft.refusal}」と答えてください。"
                f"条番号を聞かれたら「第◯条」の形だけで答え、与えられた条文の中に答えがなければ「{cfg.sft.refusal_d}」と答えてください。")
    return ("あなたは民法の条文を答えるアシスタントです。回答だけを1行で書いてください。"
            "条文を聞かれたら本文だけを書き、"
            "条番号を聞かれたら「第◯条」の形だけで答えてください。")


def instruct_prompt(tok, prompt: str, cfg) -> str:
    """Instruct 版には、チャットテンプレートで同じ質問を渡す。
    cfg.sft.instruct_drop_a_prefix が true なら末尾の「回答 」を、instruct_drop_q_prefix が true なら先頭の「質問 」を取り除く
    (課題D は先頭が「条文 」なので、途中の「質問 」は残る)。最後に前後の空白を取る。"""
    user = prompt
    if cfg.sft.instruct_drop_a_prefix:
        user = user.removesuffix(cfg.sft.a_prefix)
    if cfg.sft.instruct_drop_q_prefix:
        user = user.removeprefix(cfg.sft.q_prefix)
    user = user.strip()
    return chat_prompt(tok, instruct_system(cfg), user)


# ==================== モデルの確認(モデルを替えたら必ず通す) ====================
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


def retry_backward(compute, params, cfg) -> tuple[float, float, int, bool]:
    """compute(勾配を空にして順伝播・逆伝播し、損失を返す関数)を呼び、勾配のノルムが cfg.train.gnorm_limit 以下になるまで計算し直す。
    MPS では、逆伝播の勾配がときどき(ランダムに)異常に大きくなる。CPU では起きない。そこで、超えたらキャッシュを空けて同じバッチで計算し直す。
    計算し直しは cfg.train.max_retry 回まで。(損失、クリップする前の勾配のノルム、計算し直した回数、使ってよい勾配か) を返す。
    初出:補講10b lesson10b_open_lm_sft.py(2026-12-23 に open_lm へ移した)"""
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


def make_optimizer(params, lr: float, cfg) -> torch.optim.Optimizer:
    """AdamW を作る。cfg.train.optim_impl で更新の計算のしかた(default / fused)を選ぶ。

    fused:全部の重みの更新を 1 つの GPU の計算にまとめる。結果は同じ式で、計算の順番だけが違う
    (説明は notes/model_switch_checklist.md の「5. メモリと速さ」)。書いていなければ default(今までどおり)。
    """
    impl = cfg.train.to_dict().get("optim_impl", "default")
    kw = {"default": {}, "fused": {"fused": True}}[impl]
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.0, **kw)


def check_memory(model, cfg) -> None:
    """確認9:重み・勾配・AdamW の記録に要るメモリを見積もり、MPS で使えるメモリの目安を超えそうなら警告する。
    (途中の計算の分は含まない。1.8B を fp32 で学習したときは、メモリが限界で NaN が出た)"""
    n = sum(p.numel() for p in model.parameters())
    need = n * model_dtype(cfg).itemsize * 4 / 2**30                # 重み・勾配・AdamW の2つの記録(どれも model.dtype)
    limit = torch.mps.recommended_max_memory() / 2**30 if DEVICE == "mps" else float("inf")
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
        ids = tok(clean_aozora(path_of(cfg.paths.aozora_dir) / f"{n}.txt"), add_special_tokens=False)["input_ids"]   # BOS をつけない(adds_bos のトークナイザで、最初の片だけ形が変わるため)
        out += [ids[i:i + size] for i in range(0, len(ids) - size + 1, size)]
    return out
