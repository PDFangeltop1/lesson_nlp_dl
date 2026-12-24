"""補講10c の追加:事前学習のみの版で、課題B の答え(条番号)の出やすさを、条文ごとに測る(学習はしない。評価だけ)。

lesson10c_b_full.py で、SFT したモデルが課題B をどの条文で正解したかを調べた。そこで残った問い:
- 総則の条文が覚えやすいのは、事前学習で総則をよく見ていたからか
- sarashina 1b などが強いのは、もともと民法の条番号を知っていたからか
を確かめるため、SFT をする前のモデル(事前学習のみの版)に課題B の質問を与え、正解の条番号の損失(負の対数尤度)を測る。
事前学習のみの版は答えの形式に従えないので、生成して採点するのではなく、正解の文字列の出やすさを測る。

損失は、条番号の全部のトークンの合計(単位はナット)。同じ文字列の確率なので、トークナイザが違うモデルどうしでも比べやすい
(1 トークンあたりの平均は、トークンの切り方で変わるので使わない)。
ただ、損失そのものは「第一条」のようによく出る番号ほど小さくなり、条文を知っているかと関係なく決まってしまう(試しに測って分かった)。
そこで、本文を与えないときの損失との差(手がかり = 本文なしの損失 − 本文ありの損失)を使う。
番号そのものの出やすさは差で打ち消され、本文を見て正しい番号が出やすくなった分だけが残る(相互情報量と同じ考え方)。
形式は 2 つ:質問(SFT と同じ「質問 「冒頭」で始まる条文は何条か。回答 」)と、引用(文章でよく使う「「本文」(民法第…条)」)。

実行方法:review_nlp_dl フォルダで(オープンモデルの評価は、1 回の実行で 1 つの設定だけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10c_b_full_base.py --config dir_lesson_nlp_dl/configs/lesson10c/b_full_base/2_llmjp_440m.yaml
        # 1 つのモデルで測って保存
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10c_b_full_base.py summary
        # 保存した結果を、SFT 後の正誤(lesson10c_b_full.py の結果)と合わせて表にする
"""
from __future__ import annotations

import logging
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import ConfigError, load_config, results_dir_of, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.legal_sft import build_sft_data_abcd, task_b  # noqa: E402
from common.cfg.open_lm import init_device, load_model, load_tokenizer, encode, pad_batch, token_loss  # noqa: E402
from lesson10c_b_full import GROUPS, PARTS, part_of  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)

# --- コードの仕組みそのもの(設定ではないのでコードに書く)---
DEFAULT_CONFIG_DIR = CONFIGS_DIR / "lesson10c" / "b_full_base"   # まとめのモードで、結果の場所を知るために読む YAML のフォルダ
SFT_CONFIG_DIR = CONFIGS_DIR / "lesson10c" / "b_full"            # SFT 後の正誤(lesson10c_b_full.py の結果)の YAML のフォルダ
CITE = "「{body}」（民法"                                           # 引用の形式のプロンプト(このあとに条番号が続く)
FORMATS = ["質問", "引用"]                                          # 測る形式(表の順番)
N_BINS = 4                                                         # 損失の大きさで条文を分ける数(四分位)


@torch.no_grad()
def head_nll(model, tok, prompt: str, head: str, cfg) -> tuple[float, int]:
    """プロンプトのあとに正解の条番号を与えたときの、条番号の損失の合計(ナット)と、トークンの数を返す。"""
    x, y = encode(tok, prompt, head, True)                          # 正解ラベルは条番号の部分だけ
    n = len(tok(head, add_special_tokens=False)["input_ids"])
    ids, lab, att = pad_batch([(x, y)], tok.pad_token_id, cfg)
    return token_loss(model, ids, lab, att, cfg).item() * n, n       # token_loss は 1 トークンあたりの平均なので、数をかけて合計にする


def prompts_of(head: str, body: str, cfg) -> dict:
    """形式ごとに、(本文ありのプロンプト, 本文なしのプロンプト) を返す。"""
    return {"質問": (task_b(head, body, cfg)[0], task_b(head, "", cfg)[0]),
            "引用": (CITE.format(body=body), CITE.format(body=""))}


def run_one(cfg, run_dir: Path) -> None:
    """1 つの事前学習のみのモデルで、全部の条文の条番号の損失を測って保存する。"""
    src, _ = load_config(path_of(cfg.source_config))
    init_device(src)
    t0 = time.time()
    data = build_sft_data_abcd(src)                                # 学習のときと同じグループ分け
    tok = load_tokenizer(src.model.base_name, src)
    model = load_model(src.model.base_name, src).eval()
    log.info("事前学習のみのモデルを読み込みました: %s", src.model.base_name)
    groups = {}
    for gname in GROUPS:
        rows = []
        for h, b in data["groups"][gname]:
            row = {"head": h}
            for fmt, (with_body, no_body) in prompts_of(h, b, src).items():
                nll, n = head_nll(model, tok, with_body, h, src)
                prior, _ = head_nll(model, tok, no_body, h, src)
                row[fmt] = {"本文あり": nll, "本文なし": prior, "手がかり": prior - nll}
            row["トークン数"] = n
            rows.append(row)
        groups[gname] = rows
        log.info("%s: 手がかりの平均 %s(%d 条)", gname,
                 {f: round(statistics.mean(r[f]["手がかり"] for r in rows), 2) for f in FORMATS}, len(rows))
    save_result(run_dir, {"name": cfg.name, "model": src.model.base_name, "device": src.device, "groups": groups,
                          "config": cfg.to_dict()})
    log.info("%s 終了(%.1f分)", cfg.name, (time.time() - t0) / 60)


def summary() -> None:
    """事前学習のみの版の手がかりを、グループ・編ごとに比べ、SFT 後の正誤との関係を表にする。"""
    base = load_results(results_dir_of(DEFAULT_CONFIG_DIR))
    sft = load_results(results_dir_of(SFT_CONFIG_DIR))
    if not base:
        raise ConfigError("結果がありません。先に --config で評価を回してください")
    keys = [k for k in base if k in sft]
    names = {k: base[k]["name"] for k in keys}
    print("手がかり = 本文なしの条番号の損失 − 本文ありの損失(ナット)。大きいほど、本文を見て正しい条番号が出やすくなった")
    for fmt in FORMATS:
        print(f"\n##### 形式:{fmt} #####")
        print("=== グループごとの手がかりの平均(SFT の前なので、グループで差がないはず)===")
        print(f"{'モデル':18s}" + "".join(f"{g:>10s}" for g in GROUPS) + f"{'うち 正(>0)の割合':>16s}")
        for k in keys:
            rows = [r for g in GROUPS for r in base[k]["groups"][g]]
            pos = sum(r[fmt]["手がかり"] > 0 for r in rows) / len(rows)
            print(f"{names[k]:18s}" + "".join(f"{statistics.mean(r[fmt]['手がかり'] for r in base[k]['groups'][g]):10.2f}"
                                              for g in GROUPS) + f"{pos:16.0%}")

        print("=== 編ごとの手がかりの平均(全部の条文)===")
        parts = [p for _, _, p in PARTS]
        print(f"{'モデル':18s}" + "".join(f"{p[3:]:>8s}" for p in parts))
        for k in keys:
            rows = [r for g in GROUPS for r in base[k]["groups"][g]]
            print(f"{names[k]:18s}" + "".join(f"{statistics.mean(r[fmt]['手がかり'] for r in rows if part_of(r['head']) == p):8.2f}"
                                              for p in parts))

        print(f"=== SFT学習 の条文を手がかりで {N_BINS} つに分けたときの、SFT 後の課題B の正解率(右ほど手がかりが大きい)===")
        for k in keys:
            clue = {r["head"]: r[fmt]["手がかり"] for r in base[k]["groups"]["SFT学習"]}
            ok = {h: c for h, _, c in sft[k]["groups"]["SFT学習"]}
            order = sorted(clue, key=clue.get)
            size = -(-len(order) // N_BINS)
            cells = []
            for i in range(N_BINS):
                hs = order[i * size:(i + 1) * size]
                cells.append(f"{clue[hs[0]]:5.1f}〜{clue[hs[-1]]:5.1f}: {sum(ok[h] for h in hs) / len(hs):4.0%}")
            print(f"{names[k]:18s} " + "  ".join(cells))

        print("=== SFT 後に正解した条文と不正解の条文の、手がかりの平均(SFT学習)===")
        for k in keys:
            clue = {r["head"]: r[fmt]["手がかり"] for r in base[k]["groups"]["SFT学習"]}
            ok = [clue[h] for h, _, c in sft[k]["groups"]["SFT学習"] if c]
            ng = [clue[h] for h, _, c in sft[k]["groups"]["SFT学習"] if not c]
            print(f"{names[k]:18s} 正解 {statistics.mean(ok):6.2f}({len(ok)}条)  不正解 {statistics.mean(ng):6.2f}({len(ng)}条)")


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
