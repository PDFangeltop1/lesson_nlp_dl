"""第8回:事前学習の目的関数を比べる(GPT の次文字予測 vs BERT のマスク予測)、T5 のスパン破損の例
同じデータ(民法)・同じ大きさの Transformer を、
    CLM(Causal LM、GPT 型):因果マスクあり、全位置で次の文字を予測
    MLM(Masked LM、BERT 型):マスクなし(双方向)、15% の位置だけ元の文字を予測
で学習し、「穴埋め」と「続きの予測」の2つの課題で比べる。

実行方法:review_nlp_dl フォルダで(先に lesson7_prepare_data.py を実行しておく)。1 回に 1 つの設定を回し、最後に引数なしでまとめる
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson8_objectives.py --config dir_lesson_nlp_dl/configs/lesson8/objectives/1_clm.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson8_objectives.py --config dir_lesson_nlp_dl/configs/lesson8/objectives/2_mlm.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson8_objectives.py     # まとめ:保存した結果から表と例を出す
実行時間:CPU で 1 つの設定あたり約2〜3分
設定はすべて YAML に書く。結果は data/lesson8_results/objectives/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import logging
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.data import build_data  # noqa: E402
from common.cfg.train import lr_at  # noqa: E402  学習率(第8回の min_lr_ratio にも対応)
from common.cfg.objectives_lm import LM  # noqa: E402  モデルの定義(CLM・MLM)
from common.config import results_dir_of, setup  # noqa: E402
from common.paths import CONFIGS_DIR  # noqa: E402
from common.results import load_results, save_result  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")  # 第7回のファイルと同じログの形
CONFIG_DIR = CONFIGS_DIR / "lesson8/objectives"   # まとめのモードで、結果の場所(YAML の paths.results_dir)を知るために読む YAML のフォルダ
IGNORE = -100            # 損失を計算しない位置の印(PyTorch の cross_entropy の既定値。設定ではない)


# ==================== データ ====================
def windows(data: torch.Tensor, n: int, cfg) -> torch.Tensor:
    """ランダムな位置から長さ block_size+1 の系列を n 本切り出す。"""
    T = cfg.model.block_size
    ix = torch.randint(len(data) - T - 1, (n,))
    return torch.stack([data[i:i + T + 1] for i in ix])


def mlm_corrupt(x: torch.Tensor, mask_id: int, vocab_size: int, cfg):
    """BERT のマスク:mask_rate(15%)の位置を選び、mask_token_rate(80%)を [MASK]、
    random_token_rate(10%)をランダムな文字、残り(10%)をそのままにする。"""
    mlm = cfg.mlm
    chosen = torch.rand(x.shape) < mlm.mask_rate
    r = torch.rand(x.shape)
    inp = x.clone()
    inp[chosen & (r < mlm.mask_token_rate)] = mask_id
    rand_pos = chosen & (r >= mlm.mask_token_rate) & (r < mlm.mask_token_rate + mlm.random_token_rate)
    inp[rand_pos] = torch.randint(vocab_size - 1, (int(rand_pos.sum()),))  # [MASK] 以外の文字
    target = torch.where(chosen, x, torch.full_like(x, IGNORE))            # IGNORE は損失を計算しない印
    return inp, target


# ==================== 各フェーズ ====================
def train_phase(kind: str, train: torch.Tensor, vocab_size: int, cfg) -> tuple[LM, list[int]]:
    """kind='CLM' または 'MLM' で学習する。1ステップで損失を計算した文字数も記録する。"""
    tr = cfg.train
    torch.manual_seed(cfg.seed)
    model = LM(vocab_size, causal=(kind == "CLM"), cfg=cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tr.max_lr, betas=tuple(tr.betas), weight_decay=tr.weight_decay)
    n_targets, t0 = [], time.time()
    for step in range(tr.train_steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, cfg)
        w = windows(train, cfg.data.batch_size, cfg)
        if kind == "CLM":
            inp, target = w[:, :-1], w[:, 1:]                    # 1文字ずらし
        else:
            inp, target = mlm_corrupt(w[:, :-1], vocab_size - 1, vocab_size, cfg)
        loss = F.cross_entropy(model(inp).reshape(-1, vocab_size), target.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
        opt.step()
        n_targets.append(int((target != IGNORE).sum()))
        if step % cfg.log_interval == 0 or step == tr.train_steps - 1:
            print(f"[{kind}] step {step:5d}  loss {loss.item():.3f}  ({time.time() - t0:.0f}秒)")
    return model, n_targets


@torch.no_grad()
def val_phase(models: dict, val: torch.Tensor, mask_id: int, cfg) -> dict:
    """2つの課題で正解率を測る(models の名前が "CLM" なら CLM として、それ以外は MLM として扱う)。
    穴埋め:eval.hole_rate(15%)の位置を [MASK] にし、その文字を当てる。CLM は左側(元の文字のまま)だけを使って当てる。
    続き:系列の最後の文字を当てる。MLM は最後を [MASK] にして当てる(右側の文脈はない)。
    モデルは乱数を使わないので、1 つずつ測っても、まとめて測っても同じ穴で測る。
    """
    torch.manual_seed(cfg.seed + 1)
    res = {k: {"fill": [0, 0], "next": [0, 0]} for k in models}
    for m in models.values():
        m.eval()
    for _ in range(cfg.eval.batches):
        w = windows(val, cfg.data.batch_size, cfg)[:, :-1]      # (B, T)
        holes = torch.rand(w.shape) < cfg.eval.hole_rate
        holes[:, 0] = False                                      # CLM は位置0を当てられないので除く
        masked = w.masked_fill(holes, mask_id)
        last_masked = w.clone()
        last_masked[:, -1] = mask_id
        for k, m in models.items():
            if k == "CLM":
                pred_all = m(w).argmax(-1)                       # 位置 t の出力 = 位置 t+1 の予測
                fill_pred = torch.zeros_like(w)
                fill_pred[:, 1:] = pred_all[:, :-1]
                next_pred = pred_all[:, -2]
            else:
                fill_pred = m(masked).argmax(-1)
                next_pred = m(last_masked).argmax(-1)[:, -1]
            res[k]["fill"][0] += int((fill_pred[holes] == w[holes]).sum())
            res[k]["fill"][1] += int(holes.sum())
            res[k]["next"][0] += int((next_pred == w[:, -1]).sum())
            res[k]["next"][1] += w.size(0)
    return res


@torch.no_grad()
def demo_phase(kind: str, model: LM, vocab: list[str], cfg) -> str:
    """穴埋めの例:MLM は穴の左右を見て穴を埋め、CLM は穴の左だけを見て1文字目を予測する。予測した文字を返す。"""
    model.eval()
    text, (a, b) = cfg.demo.text, cfg.demo.span
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([[stoi[c] for c in text]])
    if kind == "MLM":
        masked = ids.clone()
        masked[0, a:b] = len(vocab) - 1
        return "".join(vocab[i] for i in model(masked).argmax(-1)[0, a:b].tolist())
    return vocab[model(ids[:, :a]).argmax(-1)[0, -1]]


def visualize(results: dict, cfg_demo: dict, cfg_t5: dict) -> None:
    """正解率の表、1ステップの学習信号の量、穴埋めの例、T5 の形式の例を表示する。"""
    print(f"\n{'モデル':<6} {'穴埋め正解率':>10} {'続きの正解率':>10} {'1ステップで損失を計算した文字数':>20}")
    for k, r in results.items():
        f, n = r["fill"], r["next"]
        print(f"{k:<6} {f[0] / f[1]:>12.1%} {n[0] / n[1]:>12.1%} {r['targets_per_step']:>20.0f}")

    text, (a, b) = cfg_demo["text"], cfg_demo["span"]
    shown = text[:a] + "□" * (b - a) + text[b:]
    print(f"\n穴埋めの例: {shown}(正解「{text[a:b]}」)")
    if "MLM" in results:
        print(f"  MLM(左右を見る): {results['MLM']['demo']}")
    if "CLM" in results:
        print(f"  CLM(左だけ見て1文字目): {results['CLM']['demo']}  ← 「{text[:a]}」の次を予測")

    span_text, spans = cfg_t5["text"], cfg_t5["spans"]
    print(f"\nT5 のスパン破損の形式(例:{span_text})")
    inp, tgt, last = "", "", 0
    for n, (s, e) in enumerate(spans):
        inp += span_text[last:s] + f"<X{n}>"
        tgt += f"<X{n}>" + span_text[s:e]
        last = e
    inp += span_text[last:]
    tgt += f"<X{len(spans)}>"
    print(f"  エンコーダへの入力: {inp}")
    print(f"  デコーダの出力   : {tgt}")


def main() -> None:
    """--config があれば 1 つの設定(CLM か MLM)で学習・評価して保存し、なければ保存した結果をまとめて表示する。"""
    if "--config" not in sys.argv:
        results = load_results(results_dir_of(CONFIG_DIR))     # YAML の名前の順(1_clm, 2_mlm)
        if results:
            first = next(iter(results.values()))
            visualize({r["kind"]: r for r in results.values()}, first["demo_cfg"], first["t5_cfg"])
        return
    cfg, run_dir = setup()
    random.seed(cfg.seed)
    train, val, vocab = build_data(cfg)
    vocab = vocab + ["[MASK]"]                    # 最後の ID を [MASK] にする
    V = len(vocab)
    kind = cfg.kind
    model, n_targets = train_phase(kind, train, V, cfg)   # n_targets: 1ステップごとに損失を計算した文字数
    res = val_phase({kind: model}, val, V - 1, cfg)[kind]
    result = {"kind": kind, **res, "targets_per_step": sum(n_targets) / len(n_targets),
              "demo": demo_phase(kind, model, vocab, cfg),
              "demo_cfg": cfg.demo.to_dict(), "t5_cfg": cfg.t5.to_dict()}
    visualize({kind: result}, result["demo_cfg"], result["t5_cfg"])
    save_result(run_dir, result)


if __name__ == "__main__":
    main()
