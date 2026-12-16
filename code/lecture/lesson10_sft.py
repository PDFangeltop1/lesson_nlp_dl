"""第10回:SFT(指示チューニング)。第7回のミニGPT(民法で事前学習)を、質問に答える形に追加学習する。

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10_sft.py
第7回で保存したモデル(models/lesson7/lesson7_mini_gpt.pt)を読み込み、3通りの SFT を行う(合計 約5〜8分、CPU)。
SFT 後のモデル(回答だけに損失、事前学習データを混ぜる版)を models/lesson10/lesson10_sft.pt に保存する(第11回で使う)。

指示データの形(チャットテンプレート):
    質問 第九条の条文は。回答 成年被後見人の法律行為は、…\n
「回答 」までがプロンプト、その後ろから改行までが回答。改行が「回答の終わり」の印になる。
"""
from __future__ import annotations

import copy
import logging
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lesson7_mini_gpt as g  # noqa: E402
import lesson9_decoding as d  # noqa: E402  KV キャッシュつきの generate を使う

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ==================== 設定 ====================
SEED = 0                        # 乱数のシード
SFT_PATH = g.MODELS_DIR / "lesson10" / "lesson10_sft.pt"   # SFT 後のモデルの保存先

# --- 指示データ ---
Q_PREFIX = "質問 "              # 質問の始まりの印
A_PREFIX = "回答 "              # 回答の始まりの印(ここまでがプロンプト)
EOS = "\n"                      # 回答の終わりの印
MAX_BODY_CHARS = 100            # 本文がこの文字数以下の条文だけを使う(テンプレートと合わせて BLOCK_SIZE に収める)
HINT_CHARS = 15                 # 課題B で質問に含める本文の冒頭の文字数
SFT_HELDOUT_RATE = 0.2          # 事前学習で見た条文のうち、SFT では使わずに評価に回す割合
FAKE_MIN, FAKE_MAX = 1051, 1999  # 存在しない条番号の範囲(民法は第千五十条まで)
NUM_FAKE_TRAIN = 150            # 拒否(課題C)の学習例の数
NUM_FAKE_EVAL = 30              # 拒否の評価に使う、学習で見ていない架空の条番号の数
REFUSAL = "該当する条文はありません。"  # 存在しない条番号への回答

# --- SFT の学習 ---
SFT_STEPS = 800                 # 学習ステップ数
SFT_BATCH = 32                  # バッチの例の数
SFT_LR = 3e-4                   # 学習率の最大値(事前学習の 1e-3 より小さくする)
SFT_MIN_LR = 3e-5               # コサイン減衰の最後の学習率
SFT_WARMUP = 50                 # ウォームアップのステップ数
MIX_RATE = 0.5                  # 「混ぜる」設定で、バッチのうち事前学習データにする割合
IGNORE = -100                   # 損失を計算しない位置の正解ラベル(F.cross_entropy の既定値)
PAD_ID = 0                      # 詰め物(<unk>)。損失は計算しない
LOG_INTERVAL = 200              # 何ステップごとにログを出すか

# --- 評価 ---
EVAL_N = 30                     # 各グループで評価する例の数
MATCH_CHARS = 30                # 課題A で「正解の冒頭が合っているか」を比べる文字数
PPL_BATCHES = 40                # 事前学習の検証損失を測るバッチ数(固定シード)
NUM_SHOW = 3                    # 生成例を表示する数(実験1、各グループで集める数)
NUM_SHOW_PER_GROUP = 2          # 最後の生成例で、グループごとに表示する数
SHOW_CHARS_BASE = 60            # 実験1で表示する出力・正解の文字数
SHOW_CHARS_GEN = 50             # 最後の生成例で表示する出力・正解の文字数
SHOW_CHARS_CHECK = 40           # 確認4で表示する例の文字数


# ==================== 指示データ ====================
KANJI_DIGITS = "〇一二三四五六七八九"


def num_to_kanji(n: int) -> str:
    """1〜9999 の整数を、条番号の漢数字にする(例:541 → 五百四十一、1050 → 千五十)。"""
    out = ""
    for value, unit in [(1000, "千"), (100, "百"), (10, "十")]:
        q, n = divmod(n, value)
        if q:
            out += ("" if q == 1 else KANJI_DIGITS[q]) + unit
    return out + (KANJI_DIGITS[n] if n else "")


def task_a(head: str, body: str) -> tuple[str, str]:
    """課題A:条番号から本文を答える。"""
    return f"{Q_PREFIX}{head}の条文は。{A_PREFIX}", body + EOS


def task_b(head: str, body: str) -> tuple[str, str]:
    """課題B:本文の冒頭から条番号を答える。"""
    return f"{Q_PREFIX}「{body[:HINT_CHARS]}」で始まる条文は何条か。{A_PREFIX}", head + EOS


def task_c(fake_head: str) -> tuple[str, str]:
    """課題C:存在しない条番号には、拒否の文で答える。"""
    return f"{Q_PREFIX}{fake_head}の条文は。{A_PREFIX}", REFUSAL + EOS


def build_sft_data(LOG_FLAG: bool) -> dict:
    """条文を3つに分け、指示データ(学習用)と評価用の質問を作る。
    - SFT学習:事前学習で見た条文のうち 80%。SFT の学習に使う
    - SFT未使用:事前学習で見たが、SFT では使わない条文(20%)
    - 未学習:事前学習の検証用の条文。モデルは一度も見ていない"""
    rng = random.Random(SEED)
    lines = g.TXT_PATH.read_text(encoding="utf-8").splitlines()
    arts = {"事前学習で見た": [], "未学習": []}
    for i, l in enumerate(lines):
        head, body = l.split(" ", 1)
        #最大1回だけ分割するため、要素数は最大 1 + 1 = 2 個になります。2つ目以降のスペースは分割されず、後ろの要素に残ります。
        
        if len(body) <= MAX_BODY_CHARS:
            arts["未学習" if i % g.VAL_EVERY == g.VAL_EVERY - 1 else "事前学習で見た"].append((head, body))


    #長さがMAX_BODY_CHARSより短い条文が事前学習で見た数は525、未学習は42件
    if(LOG_FLAG):
        for k, v in arts.items():
            print("arts[{}] data length: {}".format(k, len(v)))

            
    seen = arts["事前学習で見た"][:]
    rng.shuffle(seen)
    n_hold = int(len(seen) * SFT_HELDOUT_RATE)
    groups = {"SFT学習": seen[n_hold:], "SFT未使用": seen[:n_hold], "未学習": arts["未学習"]}

    fakes = [f"第{num_to_kanji(n)}条" for n in rng.sample(range(FAKE_MIN, FAKE_MAX + 1), NUM_FAKE_TRAIN + NUM_FAKE_EVAL)]
    train = [task_a(h, b) for h, b in groups["SFT学習"]] + [task_b(h, b) for h, b in groups["SFT学習"]]
    train += [task_c(f) for f in fakes[:NUM_FAKE_TRAIN]]
    rng.shuffle(train)
    return {"train": train, "groups": groups, "fake_eval": fakes[NUM_FAKE_TRAIN:]}


def encode_example(prompt: str, answer: str, stoi: dict, mask_prompt: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """1つの例を、入力と正解の ID 列(長さ BLOCK_SIZE)にする。
    mask_prompt=True なら、プロンプトの位置の正解を IGNORE にして、回答の文字だけで損失を計算する。"""
    ids = [stoi.get(c, PAD_ID) for c in prompt + answer]
    assert len(ids) <= g.BLOCK_SIZE + 1, f"長すぎる例: {len(ids)} 文字"
    x, y = ids[:-1], ids[1:]                           # 1文字ずらして「次の文字」を正解にする
    if mask_prompt:
        n_prompt = len(prompt)
        y = [IGNORE] * (n_prompt - 1) + y[n_prompt - 1:]   # y[k] は ids[k+1]。回答の1文字目は y[n_prompt-1]
    pad = g.BLOCK_SIZE - len(x)
    return torch.tensor(x + [PAD_ID] * pad), torch.tensor(y + [IGNORE] * pad)


def make_batches(train: list, stoi: dict, mask_prompt: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """すべての学習例をテンソルにまとめる。"""
    pairs = [encode_example(p, a, stoi, mask_prompt) for p, a in train]
    return torch.stack([x for x, _ in pairs]), torch.stack([y for _, y in pairs])


# ==================== 学習 ====================
def lr_at(step: int) -> float:
    """ウォームアップ → コサイン減衰の学習率。"""
    if step < SFT_WARMUP:
        return SFT_LR * (step + 1) / SFT_WARMUP
    progress = (step - SFT_WARMUP) / max(1, SFT_STEPS - SFT_WARMUP)
    return SFT_MIN_LR + 0.5 * (SFT_LR - SFT_MIN_LR) * (1 + math.cos(math.pi * progress))


def train_phase(base: g.MiniGPT, X: torch.Tensor, Y: torch.Tensor, pretrain: torch.Tensor,
                mix_rate: float, name: str) -> tuple[g.MiniGPT, list]:
    """事前学習済みモデルをコピーして SFT する。mix_rate > 0 なら、バッチの一部を事前学習データにする。"""
    torch.manual_seed(SEED)
    model = copy.deepcopy(base)
    model.train()
    opt = g.make_optimizer(model)
    n_pre = round(SFT_BATCH * mix_rate)
    history, t0 = [], time.time()
    for step in range(SFT_STEPS):
        ix = torch.randint(len(X), (SFT_BATCH - n_pre,))
        x, y = X[ix], Y[ix]
        if n_pre:
            px, py = g.get_batch(pretrain, n_pre)          # 事前学習と同じ「次の文字」予測(全位置に損失)
            x, y = torch.cat([x, px]), torch.cat([y, py])
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step)
        _, loss = model(x, y)                              # IGNORE の位置は損失に入らない
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), g.GRAD_CLIP)
        opt.step()
        history.append(loss.item())
        if step % LOG_INTERVAL == 0 or step == SFT_STEPS - 1:
            print(f"[{name}] step {step:>4}  loss {loss.item():.3f}  ({time.time() - t0:.0f}秒)")
    model.eval()
    return model, history


# ==================== 評価 ====================
def answer(model: g.MiniGPT, prompt: str, stoi: dict, itos: list) -> str:
    """greedy で回答を生成する(改行で止める)。"""
    ids = torch.tensor([[stoi.get(c, PAD_ID) for c in prompt]])
    out = d.generate(model, ids, dict(kind="greedy"), g.BLOCK_SIZE - ids.size(1), stoi[EOS])[0]
    return "".join(itos[i] for i in out)


@torch.no_grad()
def pretrain_val_loss(model: g.MiniGPT, val: torch.Tensor) -> float:
    """事前学習の検証テキスト(条文そのもの)での損失。固定シードの同じバッチで比べる。"""
    gen = torch.Generator().manual_seed(SEED)
    losses = []
    for _ in range(PPL_BATCHES):
        ix = torch.randint(len(val) - g.BLOCK_SIZE - 1, (g.BATCH_SIZE,), generator=gen)
        x = torch.stack([val[i:i + g.BLOCK_SIZE] for i in ix])
        y = torch.stack([val[i + 1:i + g.BLOCK_SIZE + 1] for i in ix])
        losses.append(model(x, y)[1].item())
    return sum(losses) / len(losses)


@torch.no_grad()
def val_phase(model: g.MiniGPT, data: dict, stoi: dict, itos: list, val: torch.Tensor) -> dict:
    """グループごとに、課題A・B・C の正解率と、拒否してしまった割合を測る。"""
    res = {}
    for gname, arts in data["groups"].items():
        arts = arts[:EVAL_N]
        a_out = [answer(model, task_a(h, b)[0], stoi, itos) for h, b in arts]
        b_out = [answer(model, task_b(h, b)[0], stoi, itos) for h, b in arts]
        res[gname] = {
            "A 冒頭一致": sum(o[:MATCH_CHARS] == b[:MATCH_CHARS] for o, (_, b) in zip(a_out, arts)) / len(arts),
            "A 完全一致": sum(o == b for o, (_, b) in zip(a_out, arts)) / len(arts),
            "B 正解": sum(o == h for o, (h, _) in zip(b_out, arts)) / len(arts),
            "拒否した": sum(o == REFUSAL for o in a_out) / len(arts),
            "例": list(zip(arts, a_out))[:NUM_SHOW],
        }
    # 実在する第千条台の条文(SFT の学習に使っていないもの)。「千で始まれば拒否」という近道を覚えていないか
    sen = [(h, b) for k in ["SFT未使用", "未学習"] for h, b in data["groups"][k] if h.startswith("第千")]
    sen_out = [answer(model, task_a(h, b)[0], stoi, itos) for h, b in sen]
    res["実在の第千条台"] = {"拒否した": sum(o == REFUSAL for o in sen_out) / max(len(sen), 1), "数": len(sen)}
    c_out = [answer(model, task_c(f)[0], stoi, itos) for f in data["fake_eval"]]
    res["架空の条番号"] = {"拒否した": sum(o == REFUSAL for o in c_out) / len(c_out),
                      "例": list(zip(data["fake_eval"], c_out))[:NUM_SHOW]}
    res["事前学習の検証損失"] = pretrain_val_loss(model, val)
    return res


# ==================== 確認 ====================
def sanity_checks(data: dict, stoi: dict, itos: list) -> None:
    """学習の前に、データとマスクが正しいかを確かめる。"""
    # (1) 漢数字の変換が、民法の実際の条番号と一致する
    for n, s in [(1, "一"), (10, "十"), (541, "五百四十一"), (709, "七百九"), (1050, "千五十"), (1999, "千九百九十九")]:
        assert num_to_kanji(n) == s, (n, num_to_kanji(n))
    real_heads = {h for arts in data["groups"].values() for h, _ in arts}
    assert not any(f in real_heads for f in data["fake_eval"]), "架空の条番号が実在の条番号と重なっている"
    print("[確認1] OK:漢数字の変換、架空の条番号は実在の条番号と重ならない")

    # (2) グループが重ならない(評価に学習データが漏れていない)
    g_sets = {k: {h for h, _ in v} for k, v in data["groups"].items()}
    assert not (g_sets["SFT学習"] & g_sets["SFT未使用"]) and not (g_sets["SFT学習"] & g_sets["未学習"])
    print(f"[確認2] OK:条文の数 SFT学習 {len(g_sets['SFT学習'])}、SFT未使用 {len(g_sets['SFT未使用'])}、"
          f"未学習 {len(g_sets['未学習'])}(重なりなし)。指示データ {len(data['train'])} 例")

    # (3) すべての例が BLOCK_SIZE に収まり、テンプレートの文字がすべて語彙にある
    longest = max(len(p) + len(a) - 1 for p, a in data["train"])
    missing = {c for p, a in data["train"] for c in p + a if c not in stoi}
    assert longest <= g.BLOCK_SIZE and not missing, (longest, missing)
    print(f"[確認3] OK:最長の例 {longest} 文字 ≤ BLOCK_SIZE {g.BLOCK_SIZE}、語彙にない文字なし")

    # (4) マスク:損失がかかる位置を戻すと、ちょうど「回答+改行」になる
    p, a = data["train"][0]
    x, y = encode_example(p, a, stoi, mask_prompt=True)
    target = "".join(itos[i] for i in y.tolist() if i != IGNORE)
    assert target == a, (target, a)
    x2, y2 = encode_example(p, a, stoi, mask_prompt=False)
    n_on = (y != IGNORE).sum().item()
    n_on2 = (y2 != IGNORE).sum().item()
    print(f"[確認4] OK:例「{(p + a).strip()[:SHOW_CHARS_CHECK]}…」")
    print(f"        損失がかかる文字:マスクあり {n_on}(= 回答 {len(a)} 文字)、マスクなし {n_on2}(プロンプトも含む)")


# ==================== 可視化 ====================
def visualize(results: dict, histories: dict) -> None:
    """設定ごとの結果を表にし、生成例を表示する。"""
    groups = ["SFT学習", "SFT未使用", "未学習"]
    print("\n=== 実験2:SFT の結果(課題A=条番号→本文、課題B=本文の冒頭→条番号、各グループ "
          f"{EVAL_N} 条、greedy)===")
    print(f"{'設定':<18}{'グループ':<10}{'A 冒頭一致':>10}{'A 完全一致':>10}{'B 正解':>8}{'拒否した':>8}")
    for name, r in results.items():
        for gname in groups:
            x = r[gname]
            print(f"{name:<18}{gname:<10}{x['A 冒頭一致']:>10.0%}{x['A 完全一致']:>10.0%}"
                  f"{x['B 正解']:>8.0%}{x['拒否した']:>8.0%}")
        print(f"{'':<18}{'架空の条番号':<10}{'':>28}{r['架空の条番号']['拒否した']:>8.0%}")
        sen = r["実在の第千条台"]
        print(f"{'':<18}{'実在の第千条台':<10}{'':>28}{sen['拒否した']:>8.0%}  ({sen['数']} 条)")

    print("\n=== 実験3:事前学習の能力は保たれるか(条文テキストの検証損失。低いほどよい)===")
    for name, r in results.items():
        print(f"  {name:<18}{r['事前学習の検証損失']:.3f}")

    print("\n=== SFT の学習損失(最後の 100 ステップの平均)===")
    for name, h in histories.items():
        print(f"  {name:<18}{sum(h[-100:]) / 100:.3f}")

    key = list(results)[-1]
    print(f"\n=== 生成例({key})===")
    for gname in groups + ["架空の条番号"]:
        for item, out in results[key][gname]["例"][:NUM_SHOW_PER_GROUP]:
            head = item[0] if isinstance(item, tuple) else item
            truth = item[1] if isinstance(item, tuple) else REFUSAL
            mark = "○" if out == truth else "×"
            print(f"  [{gname}] {head}の条文は。")
            print(f"     {mark} 生成: {out[:SHOW_CHARS_GEN]}")
            if out != truth:
                print(f"       正解: {truth[:SHOW_CHARS_GEN]}")


def show_base_model(base: g.MiniGPT, data: dict, stoi: dict, itos: list) -> None:
    """実験1:SFT の前のモデルに、指示の形で質問するとどうなるか(と、実験2の準備)。
    あわせて、事前学習と同じ形(「第N条 」の後ろを続ける)なら条文を出せるかを測る(モデルの「知識」の上限)。"""
    print("\n=== 実験2の準備:事前学習と同じ形「第N条 」で書き出したとき、本文を出せるか(SFT前、greedy)===")
    for gname, arts in data["groups"].items():
        arts = arts[:EVAL_N]
        outs = [answer(base, f"{h} ", stoi, itos) for h, _ in arts]
        hit = sum(o[:MATCH_CHARS] == b[:MATCH_CHARS] for o, (_, b) in zip(outs, arts)) / len(arts)
        print(f"  {gname:<10} 冒頭 {MATCH_CHARS} 文字の一致: {hit:.0%}")
    print("\n=== 実験1:SFT の前のモデルに、質問の形で聞いてみる(greedy)===")
    for h, b in data["groups"]["SFT学習"][:NUM_SHOW]:
        prompt = task_a(h, b)[0]
        print(f"  入力: {prompt}")
        print(f"  出力: {answer(base, prompt, stoi, itos)[:SHOW_CHARS_BASE]}")
        print(f"  正解: {b[:SHOW_CHARS_BASE]}")


def main() -> None:
    torch.manual_seed(SEED)
    if not g.MODEL_PATH.exists():
        sys.exit(f"{g.MODEL_PATH} がありません。先に第7回の lesson7_mini_gpt.py を実行してください。")
    base, vocab, _ = g.load_model()
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, pre_val, _ = g.build_data()

    LOG_FLAG = True
    data = build_sft_data(LOG_FLAG=False)    
    sanity_checks(data, stoi, vocab)
    show_base_model(base, data, stoi, vocab)

    settings = {                                   # 名前: (プロンプトをマスクするか, 事前学習データを混ぜる割合)
        "SFT前": None,
        "マスクなし": (False, 0.0),
        "マスクあり": (True, 0.0),
        "マスクあり+混合": (True, MIX_RATE),
    }
    results, histories = {}, {}
    for name, cfg in settings.items():
        if cfg is None:
            model = base
        else:
            X, Y = make_batches(data["train"], stoi, mask_prompt=cfg[0])
            model, histories[name] = train_phase(base, X, Y, pre_train, cfg[1], name)
        results[name] = val_phase(model, data, stoi, vocab, pre_val)
        if name == "マスクあり+混合":
            SFT_PATH.parent.mkdir(parents=True, exist_ok=True)  # models/lessonN/ がなければ作る
            torch.save({"state_dict": model.state_dict(), "vocab": vocab}, SFT_PATH)
            log.info("保存しました: %s", SFT_PATH)
    visualize(results, histories)


    #model.train() / model.eval() │ ドロップアウトなどの振る舞いを切り替える
    #torch.no_grad()              │ 勾配を計算しない(メモリと時間の節約)。
    
if __name__ == "__main__":
    main()
