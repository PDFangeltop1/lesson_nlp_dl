"""補講10c の追加:事前学習のみの版が、条文と条番号の結びつきをもともと知っていたかを、候補の中での正解の順位で測る(学習はしない)。

lesson10c_b_full_base.py の「手がかり」は、本文ありと本文なしの 2 つの違う形のプロンプトを比べたので、形の違いが混ざって弱かった。
ここでは、プロンプトを 1 つに固定し、続きの条番号だけを、正解と候補(民法の並びで前後 n_near 条 + でたらめに n_random 条)に替えて、
条番号の損失(合計、ナット)を比べる。正解が何位かを見る。候補どうしは同じプロンプトなので、形の違いは入らない。
- 順位(そのまま):損失が小さい順。ただ「第一条」のようによく出る番号は、条文と関係なく上に来る
- 順位(差):本文なしのプロンプトでの損失を引いた値(手がかり)で並べる。番号そのものの出やすさを打ち消す
条番号のあとに区切りの文字(質問は改行、引用は「）」)をつけて測る(「第五百二十条」が「第五百二十条の二」の途中として得をしないように)。
偶然なら、正解の順位は候補の数の真ん中あたりになる。

実行方法:review_nlp_dl フォルダで(オープンモデルの評価は、1 回の実行で 1 つの設定だけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10c_b_rank.py --config dir_lesson_nlp_dl/configs/lesson10c/b_rank/2_llmjp_440m.yaml
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10c_b_rank.py summary
"""
from __future__ import annotations

import logging
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import ConfigError, load_config, results_dir_of, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.legal_sft import build_sft_data_abcd, law_txt  # noqa: E402
from common.cfg.open_lm import IGNORE, encode, init_device, load_model, load_tokenizer, pad_batch  # noqa: E402
from lesson10c_b_full import GROUPS, part_of  # noqa: E402
from lesson10c_b_full_base import FORMATS, prompts_of  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)

DEFAULT_CONFIG_DIR = CONFIGS_DIR / "lesson10c" / "b_rank"   # まとめのモードで読む YAML のフォルダ
SFT_CONFIG_DIR = CONFIGS_DIR / "lesson10c" / "b_full"       # SFT 後の正誤(lesson10c_b_full.py の結果)
END = {"質問": "\n", "引用": "）"}                              # 条番号のあとにつける区切り
SCORES = ["そのまま", "差"]                                    # 並べ方
N_BINS = 4                                                   # 順位で条文を分ける数


@torch.no_grad()
def answer_nll(model, tok, prompt: str, answers: list[str], cfg) -> list[float]:
    """同じプロンプトのあとに、それぞれの答えを続けたときの、答えの部分の損失の合計(ナット)を返す。"""
    ids, lab, att = pad_batch([encode(tok, prompt, a, True) for a in answers], tok.pad_token_id, cfg)
    dev = next(model.parameters()).device
    ids, lab, att = ids.to(dev), lab.to(dev), att.to(dev)
    h = model.get_decoder()(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    y = lab[:, 1:]
    pos = (y != IGNORE).any(0).nonzero().flatten().tolist()
    lo, hi = pos[0], pos[-1] + 1                                # 答えのある位置だけを出力層にかける(メモリ節約)
    logits = model.get_output_embeddings()(h[:, lo:hi]).float()
    ce = F.cross_entropy(logits.transpose(1, 2), y[:, lo:hi], ignore_index=IGNORE, reduction="none")
    return ce.sum(1).tolist()                                   # IGNORE の位置は 0 なので、そのまま足せる


def candidates(head: str, order: list[str], rng: random.Random, cfg) -> list[str]:
    """正解と、民法の並びで前後 n_near 条、それ以外からでたらめに n_random 条を返す(先頭が正解)。"""
    i = order.index(head)
    near = [order[j] for j in range(i - cfg.rank.n_near, i + cfg.rank.n_near + 1) if 0 <= j < len(order) and j != i]
    rest = [h for h in order if h != head and h not in near]
    return [head] + near + rng.sample(rest, cfg.rank.n_random)


def rank_of(scores: list[float]) -> int:
    """先頭(正解)が、小さい順で何位か(同点は不利な側に数える)。"""
    return 1 + sum(s <= scores[0] for s in scores[1:])


def run_one(cfg, run_dir: Path) -> None:
    """1 つの事前学習のみのモデルで、全部の条文の正解の順位を測って保存する。"""
    src, _ = load_config(path_of(cfg.source_config))
    init_device(src)
    t0 = time.time()
    data = build_sft_data_abcd(src)
    order = [l.split(" ", 1)[0] for l in law_txt(src).read_text(encoding="utf-8").splitlines()]   # 民法の並び(枝番号も含む)
    tok = load_tokenizer(src.model.base_name, src)
    model = load_model(src.model.base_name, src).eval()
    log.info("事前学習のみのモデルを読み込みました: %s(候補 %d 個)", src.model.base_name, 1 + 2 * cfg.rank.n_near + cfg.rank.n_random)
    rng = random.Random(cfg.rank.seed)
    groups = {}
    for gname in GROUPS:
        rows = []
        for h, b in data["groups"][gname]:
            cands = candidates(h, order, rng, cfg)
            row = {"head": h, "候補": cands}
            for fmt, (with_body, no_body) in prompts_of(h, b, src).items():
                ans = [c + END[fmt] for c in cands]
                nb = answer_nll(model, tok, with_body, ans, src)
                nn = answer_nll(model, tok, no_body, ans, src)
                diff = [x - y for x, y in zip(nb, nn)]           # 小さいほど、本文を見て出やすくなった
                row[fmt] = {"本文あり": nb, "本文なし": nn, "順位": {"そのまま": rank_of(nb), "差": rank_of(diff)}}
            rows.append(row)
        groups[gname] = rows
        log.info("%s: 正解の順位の平均 %s(%d 条)", gname,
                 {f: {s: round(statistics.mean(r[f]["順位"][s] for r in rows), 1) for s in SCORES} for f in FORMATS}, len(rows))
    save_result(run_dir, {"name": cfg.name, "model": src.model.base_name, "device": src.device, "groups": groups,
                          "config": cfg.to_dict()})
    log.info("%s 終了(%.1f分)", cfg.name, (time.time() - t0) / 60)


def summary() -> None:
    """正解の順位を、グループ・編ごとに比べ、SFT 後の正誤との関係を表にする。"""
    base = load_results(results_dir_of(DEFAULT_CONFIG_DIR))
    sft = load_results(results_dir_of(SFT_CONFIG_DIR))
    if not base:
        raise ConfigError("結果がありません。先に --config で評価を回してください")
    for k, r in base.items():
        n = len(r["groups"][GROUPS[0]][0]["候補"])
        print(f"##### {r['name']}(候補 {n} 個。偶然なら順位の平均は {(n + 1) / 2:.1f}、1 位の割合は {1 / n:.0%})#####")
        for fmt in FORMATS:
            for s in SCORES:
                print(f"\n=== 形式:{fmt}、並べ方:{s} ===")
                for g in GROUPS:
                    rk = [x[fmt]["順位"][s] for x in r["groups"][g]]
                    print(f"{g:8s} 順位の平均 {statistics.mean(rk):5.1f}  1 位 {sum(v == 1 for v in rk) / len(rk):4.0%}  "
                          f"3 位以内 {sum(v <= 3 for v in rk) / len(rk):4.0%}({len(rk)} 条)")
                rows = [x for g in GROUPS for x in r["groups"][g]]
                print("編ごとの順位の平均:" + "  ".join(
                    f"{p[3:]} {statistics.mean(x[fmt]['順位'][s] for x in rows if part_of(x['head']) == p):.1f}"
                    for p in sorted({part_of(x['head']) for x in rows}, key=lambda p: p[:2])))
                if k not in sft:
                    continue
                ok = {h: c for h, _, c in sft[k]["groups"]["SFT学習"]}
                rk = {x["head"]: x[fmt]["順位"][s] for x in r["groups"]["SFT学習"]}
                hs = sorted(rk, key=rk.get)
                size = -(-len(hs) // N_BINS)
                print(f"SFT学習 を順位で {N_BINS} つに分けたときの、SFT 後の課題B の正解率(左ほど順位が上):" + "  ".join(
                    f"{rk[part[0]]}〜{rk[part[-1]]}位 {sum(ok[h] for h in part) / len(part):.0%}"
                    for part in (hs[i * size:(i + 1) * size] for i in range(N_BINS))))
                a = [rk[h] for h in rk if ok[h]]
                b = [rk[h] for h in rk if not ok[h]]
                print(f"SFT 後に正解した条文の順位の平均 {statistics.mean(a):.1f}({len(a)} 条)  不正解 {statistics.mean(b):.1f}({len(b)} 条)")


def main() -> None:
    """--config があれば 1 つのモデルで測り、summary なら結果を表にする。"""
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary()
        return
    cfg, run_dir = setup()
    try:
        run_one(cfg, run_dir)
    except Exception:
        log.exception("エラーで止まりました")
        raise


if __name__ == "__main__":
    main()
