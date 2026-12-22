"""第10回:SFT(指示チューニング)。第7回のミニGPT(民法で事前学習)を、質問に答える形に追加学習する。

実行方法:review_nlp_dl フォルダで。1 回に 1 つの設定を回し(同時に回してよい)、最後に引数なしでまとめの表を出す
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10_sft.py --config dir_lesson_nlp_dl/configs/lesson10/sft/1_base.yaml
    (2_nomask.yaml、3_mask.yaml、4_mask_mix.yaml も同じように回す。1つ 約2〜3分、CPU)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10_sft.py     # まとめ
設定はすべて YAML(configs/lesson10/sft/)に書く。第7回で保存したモデル(models/lesson7/lesson7_mini_gpt.pt)を読み込む。
4_mask_mix(回答だけに損失、事前学習データを混ぜる版)は、SFT 後のモデルを models/lesson10/lesson10_sft.pt に保存する(第11回で使う)。
結果は data/lesson10_results/sft/<YAML の名前>/ に保存する。

指示データの形(チャットテンプレート):
    質問 第九条の条文は。回答 成年被後見人の法律行為は、…\n
「回答 」までがプロンプト、その後ろから改行までが回答。改行が「回答の終わり」の印になる。
"""
from __future__ import annotations

import copy
import logging
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import results_dir_of, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.data import build_data, get_batch  # noqa: E402
from common.cfg.minigpt import MiniGPT, load_model  # noqa: E402
from common.cfg.train import lr_at, make_optimizer  # noqa: E402
from common.cfg.decoding import generate  # noqa: E402  第9回の部品
# 第10回で作った指示データの部品(テンプレートの印、課題A/B/C、データの分け方、ID 列への変換)は common/cfg/legal_sft.py にあります
from common.cfg.legal_sft import (IGNORE, PAD_ID, num_to_kanji, task_a, task_b, task_c, build_sft_data, encode_example, make_batches)  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

CONFIG_DIR = CONFIGS_DIR / "lesson10/sft"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ
GROUPS = ["SFT学習", "SFT未使用", "未学習"]            # 評価する条文のグループ(build_sft_data が作る名前)


# ==================== 学習 ====================
def train_phase(base: MiniGPT, X: torch.Tensor, Y: torch.Tensor, pretrain: torch.Tensor,
                cfg) -> tuple[MiniGPT, list]:
    """事前学習済みモデルをコピーして SFT する。mix_rate > 0 なら、バッチの一部を事前学習データにする。
    学習率は common.cfg.train.lr_at(ウォームアップ → コサイン減衰。cfg.train の値を使う)。"""
    tr, name = cfg.train, cfg.name
    SFT_STEPS, SFT_BATCH, LOG_INTERVAL = tr.train_steps, tr.batch_size, tr.log_interval
    torch.manual_seed(cfg.seed)
    model = copy.deepcopy(base)
    model.train()
    opt = make_optimizer(model, cfg)
    n_pre = round(SFT_BATCH * cfg.setting.mix_rate)
    history, t0 = [], time.time()
    for step in range(SFT_STEPS):
        ix = torch.randint(len(X), (SFT_BATCH - n_pre,))
        x, y = X[ix], Y[ix]
        if n_pre:
            px, py = get_batch(pretrain, cfg, n_pre)          # 事前学習と同じ「次の文字」予測(全位置に損失)
            x, y = torch.cat([x, px]), torch.cat([y, py])
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, cfg)
        _, loss = model(x, y)                              # IGNORE の位置は損失に入らない
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
        opt.step()
        history.append(loss.item())
        if step % LOG_INTERVAL == 0 or step == SFT_STEPS - 1:
            print(f"[{name}] step {step:>4}  loss {loss.item():.3f}  ({time.time() - t0:.0f}秒)")
    model.eval()
    return model, history


# ==================== 評価 ====================
def answer(model: MiniGPT, prompt: str, stoi: dict, itos: list, cfg) -> str:
    """greedy で回答を生成する(回答の終わりの印 cfg.sft.eos で止める)。"""
    ids = torch.tensor([[stoi.get(c, PAD_ID) for c in prompt]])
    out = generate(model, ids, dict(kind="greedy"), model.block_size - ids.size(1), stoi[cfg.sft.eos])[0]
    return "".join(itos[i] for i in out)


@torch.no_grad()
def pretrain_val_loss(model: MiniGPT, val: torch.Tensor, cfg) -> float:
    """事前学習の検証テキスト(条文そのもの)での損失。固定シードの同じバッチで比べる。"""
    BLOCK_SIZE, BATCH_SIZE, PPL_BATCHES = cfg.model.block_size, cfg.data.batch_size, cfg.eval.ppl_batches
    gen = torch.Generator().manual_seed(cfg.seed)
    losses = []
    for _ in range(PPL_BATCHES):
        ix = torch.randint(len(val) - BLOCK_SIZE - 1, (BATCH_SIZE,), generator=gen)
        x = torch.stack([val[i:i + BLOCK_SIZE] for i in ix])
        y = torch.stack([val[i + 1:i + BLOCK_SIZE + 1] for i in ix])
        losses.append(model(x, y)[1].item())
    return sum(losses) / len(losses)


@torch.no_grad()
def val_phase(model: MiniGPT, data: dict, stoi: dict, itos: list, val: torch.Tensor, cfg, num_show: int = 3) -> dict:
    """グループごとに、課題A・B・C の正解率と、拒否してしまった割合を測る。生成例は num_show 個ずつ残す。"""
    EVAL_N, MATCH_CHARS, REFUSAL, NUM_SHOW = cfg.eval.n, cfg.eval.match_chars, cfg.sft.refusal, num_show
    ans = lambda m, p: answer(m, p, stoi, itos, cfg)
    res = {}
    for gname, arts in data["groups"].items():
        arts = arts[:EVAL_N]
        a_out = [ans(model, task_a(h, b, cfg)[0]) for h, b in arts]
        b_out = [ans(model, task_b(h, b, cfg)[0]) for h, b in arts]
        res[gname] = {
            "A 冒頭一致": sum(o[:MATCH_CHARS] == b[:MATCH_CHARS] for o, (_, b) in zip(a_out, arts)) / len(arts),
            "A 完全一致": sum(o == b for o, (_, b) in zip(a_out, arts)) / len(arts),
            "B 正解": sum(o == h for o, (h, _) in zip(b_out, arts)) / len(arts),
            "拒否した": sum(o == REFUSAL for o in a_out) / len(arts),
            "例": list(zip(arts, a_out))[:NUM_SHOW],
        }
    # 実在する第千条台の条文(SFT の学習に使っていないもの)。「千で始まれば拒否」という近道を覚えていないか
    sen = [(h, b) for k in ["SFT未使用", "未学習"] for h, b in data["groups"][k] if h.startswith("第千")]
    sen_out = [ans(model, task_a(h, b, cfg)[0]) for h, b in sen]
    res["実在の第千条台"] = {"拒否した": sum(o == REFUSAL for o in sen_out) / max(len(sen), 1), "数": len(sen)}
    c_out = [ans(model, task_c(f, cfg)[0]) for f in data["fake_eval"]]
    res["架空の条番号"] = {"拒否した": sum(o == REFUSAL for o in c_out) / len(c_out),
                      "例": list(zip(data["fake_eval"], c_out))[:NUM_SHOW]}
    res["事前学習の検証損失"] = pretrain_val_loss(model, val, cfg)
    return res


# ==================== 確認 ====================
def sanity_checks(data: dict, stoi: dict, itos: list, cfg) -> None:
    """学習の前に、データとマスクが正しいかを確かめる。"""
    BLOCK_SIZE, SHOW_CHARS_CHECK = cfg.model.block_size, cfg.show.chars_check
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
    assert longest <= BLOCK_SIZE and not missing, (longest, missing)
    print(f"[確認3] OK:最長の例 {longest} 文字 ≤ BLOCK_SIZE {BLOCK_SIZE}、語彙にない文字なし")

    # (4) マスク:損失がかかる位置を戻すと、ちょうど「回答+改行」になる
    p, a = data["train"][0]
    x, y = encode_example(p, a, stoi, True, cfg)
    target = "".join(itos[i] for i in y.tolist() if i != IGNORE)
    assert target == a, (target, a)
    x2, y2 = encode_example(p, a, stoi, False, cfg)
    n_on = (y != IGNORE).sum().item()
    n_on2 = (y2 != IGNORE).sum().item()
    print(f"[確認4] OK:例「{(p + a).strip()[:SHOW_CHARS_CHECK]}…」")
    print(f"        損失がかかる文字:マスクあり {n_on}(= 回答 {len(a)} 文字)、マスクなし {n_on2}(プロンプトも含む)")


# ==================== 可視化 ====================
def visualize(results: dict, histories: dict, cfg) -> None:
    """設定ごとの結果を表にし、生成例を表示する(生成例は最後の設定のもの)。"""
    groups, EVAL_N, REFUSAL = GROUPS, cfg.eval.n, cfg.sft.refusal
    NUM_SHOW_PER_GROUP, SHOW_CHARS_GEN = cfg.show.num_show_per_group, cfg.show.chars_gen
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
            head = item[0] if isinstance(item, (tuple, list)) else item     # 保存した JSON ではタプルがリストになる
            truth = item[1] if isinstance(item, (tuple, list)) else REFUSAL
            mark = "○" if out == truth else "×"
            print(f"  [{gname}] {head}の条文は。")
            print(f"     {mark} 生成: {out[:SHOW_CHARS_GEN]}")
            if out != truth:
                print(f"       正解: {truth[:SHOW_CHARS_GEN]}")


def show_base_model(base: MiniGPT, data: dict, stoi: dict, itos: list, cfg) -> None:
    """実験1:SFT の前のモデルに、指示の形で質問するとどうなるか(と、実験2の準備)。
    あわせて、事前学習と同じ形(「第N条 」の後ろを続ける)なら条文を出せるかを測る(モデルの「知識」の上限)。"""
    EVAL_N, MATCH_CHARS = cfg.eval.n, cfg.eval.match_chars
    NUM_SHOW, SHOW_CHARS_BASE = cfg.show.num_show, cfg.show.chars_base
    print("\n=== 実験2の準備:事前学習と同じ形「第N条 」で書き出したとき、本文を出せるか(SFT前、greedy)===")
    for gname, arts in data["groups"].items():
        arts = arts[:EVAL_N]
        outs = [answer(base, f"{h} ", stoi, itos, cfg) for h, _ in arts]
        hit = sum(o[:MATCH_CHARS] == b[:MATCH_CHARS] for o, (_, b) in zip(outs, arts)) / len(arts)
        print(f"  {gname:<10} 冒頭 {MATCH_CHARS} 文字の一致: {hit:.0%}")
    print("\n=== 実験1:SFT の前のモデルに、質問の形で聞いてみる(greedy)===")
    for h, b in data["groups"]["SFT学習"][:NUM_SHOW]:
        prompt = task_a(h, b, cfg)[0]
        print(f"  入力: {prompt}")
        print(f"  出力: {answer(base, prompt, stoi, itos, cfg)[:SHOW_CHARS_BASE]}")
        print(f"  正解: {b[:SHOW_CHARS_BASE]}")


def main() -> None:
    """--config があれば 1 つの設定で SFT・評価して保存し、なければ保存した結果をまとめて表にする"""
    if "--config" not in sys.argv:
        results = load_results(results_dir_of(CONFIG_DIR))      # YAML の名前の順(1_base, 2_nomask, 3_mask, 4_mask_mix)
        if results:
            from common.config import Settings  # noqa: E402  表に使う設定だけを読む
            rs = list(results.values())
            visualize({r["name"]: r["res"] for r in rs}, {r["name"]: r["history"] for r in rs if r["history"]},
                      Settings(rs[-1]["table_cfg"]))
        return
    cfg, run_dir = setup()
    torch.manual_seed(cfg.seed)
    model_path = path_of(cfg.paths.models_dir) / cfg.model_path
    if not model_path.exists():
        sys.exit(f"{model_path} がありません。先に第7回の lesson7_mini_gpt.py を実行してください。")
    base, vocab, _ = load_model(cfg, model_path)
    base.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    pre_train, pre_val, _ = build_data(cfg)
    data = build_sft_data(cfg, LOG_FLAG=False)
    sanity_checks(data, stoi, vocab, cfg)

    st, history = cfg.setting, None
    if not st.sft:                                   # SFT 前のモデル:実験1と実験2の準備を表示して、そのまま評価する
        show_base_model(base, data, stoi, vocab, cfg)
        model = base
    else:
        X, Y = make_batches(data["train"], stoi, st.mask_prompt, cfg)
        model, history = train_phase(base, X, Y, pre_train, cfg)
    res = val_phase(model, data, stoi, vocab, pre_val, cfg, cfg.show.num_show)
    if cfg.save_path:
        sft_path = path_of(cfg.paths.models_dir) / cfg.save_path
        sft_path.parent.mkdir(parents=True, exist_ok=True)  # models/lessonN/ がなければ作る
        torch.save({"state_dict": model.state_dict(), "vocab": vocab}, sft_path)
        log.info("保存しました: %s", sft_path)
    visualize({cfg.name: res}, {cfg.name: history} if history else {}, cfg)
    table_cfg = {"eval": cfg.eval.to_dict(), "sft": {"refusal": cfg.sft.refusal}, "show": cfg.show.to_dict()}
    save_result(run_dir, {"name": cfg.name, "res": res, "history": history, "table_cfg": table_cfg})


if __name__ == "__main__":
    main()
