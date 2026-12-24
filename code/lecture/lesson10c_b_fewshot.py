"""補講10c の追加:事前学習のみの版に、例(本文の冒頭 → 条番号)を 3 つ見せてから課題B を解かせる(few-shot。学習はしない。評価だけ)。

lesson10c_b_full_base.py の「手がかり」(本文なしの損失 − 本文ありの損失)は、プロンプトの形の違いに強く反応して、
「事前学習のみの版が、もともと条番号を知っていたか」を測れなかった。
そこで、事前学習のみの版に実際に答えさせる。事前学習のみの版は「質問 … 回答 」の形式に慣れていないので、
答え方の例を先に 3 つ見せて、形式が分からないせいで間違えることを減らす。
- 1 つのモデルの評価:全部の条文(例に使った 3 条は除く)で生成して、条文ごとの出力と正誤を保存する
- まとめ:モデルごとの正解率(95% の範囲つき)、番号の範囲ごとの正解率(総則と物権の比べ)、SFT 後の正誤との関係

実行方法:review_nlp_dl フォルダで(オープンモデルの評価は、1 回の実行で 1 つの設定だけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10c_b_fewshot.py --config dir_lesson_nlp_dl/configs/lesson10c/b_fewshot/2_llmjp_440m.yaml
        # 1 つのモデルで評価して保存
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10c_b_fewshot.py summary
        # 保存した結果を、SFT 後の正誤(lesson10c_b_full.py の結果)と合わせて表にする
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import ConfigError, load_config, results_dir_of, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.legal_sft import build_sft_data_abcd  # noqa: E402
from common.cfg.open_lm import init_device, load_model, load_tokenizer, generate  # noqa: E402
from common.cfg.legal_eval import score  # noqa: E402
from lesson10c_b_full import GROUPS, head_number, rate_line  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)

# --- コードの仕組みそのもの(設定ではないのでコードに書く)---
DEFAULT_CONFIG_DIR = CONFIGS_DIR / "lesson10c" / "b_fewshot"   # まとめのモードで、結果の場所を知るために読む YAML のフォルダ
SFT_CONFIG_DIR = CONFIGS_DIR / "lesson10c" / "b_full"          # SFT 後の正誤(lesson10c_b_full.py の結果)の YAML のフォルダ
INTRO = "民法の条文の書き出しと、その条番号。\n"                  # プロンプトの最初の 1 行
LINE = "「{hint}」→民法{head}\n"                                 # 例の 1 行(問題の行は、{head} の手前で止める)
# 番号の範囲(lesson10c_number_size.py と同じ分け方。総則 100〜174 と物権 175〜249 は桁がそろう)
RANGES = [(1, 99, "1〜99"), (100, 174, "総則 100〜174"), (175, 249, "物権 175〜249"), (250, 724, "250〜724"), (725, 9999, "725〜")]


def fewshot_prompt(shots: list[tuple[str, str]], body: str, hint_chars: int) -> str:
    """例の条文(条番号, 本文)を並べ、最後に問題の条文の冒頭を置いたプロンプトを作る。"""
    lines = "".join(LINE.format(hint=b[:hint_chars], head=h) for h, b in shots)
    return INTRO + lines + "「" + body[:hint_chars] + "」→民法"


def find_shots(data: dict, heads: list[str]) -> list[tuple[str, str]]:
    """YAML で指定した条番号の (条番号, 本文) を、全部のグループから探して返す。"""
    body = {h: b for g in GROUPS for h, b in data["groups"][g]}
    missing = [h for h in heads if h not in body]
    if missing:
        raise ConfigError(f"例に使う条文が見つかりません: {missing}")
    return [(h, body[h]) for h in heads]


def run_one(cfg, run_dir: Path) -> None:
    """1 つの事前学習のみのモデルで、例つきの課題B を全部の条文で解かせて、出力と正誤を保存する。"""
    src, _ = load_config(path_of(cfg.source_config))
    init_device(src)
    t0 = time.time()
    data = build_sft_data_abcd(src)                                # 学習のときと同じグループ分け
    shots = find_shots(data, list(cfg.fewshot_heads))
    tok = load_tokenizer(src.model.base_name, src)
    model = load_model(src.model.base_name, src).eval()
    log.info("事前学習のみのモデルを読み込みました: %s", src.model.base_name)
    print("[確認] プロンプトの例(1 問目):\n" + fewshot_prompt(shots, data["groups"][GROUPS[0]][0][1], src.sft.hint_chars))

    groups = {}
    for gname in GROUPS:
        arts = [(h, b) for h, b in data["groups"][gname] if h not in cfg.fewshot_heads]   # 例に使った条文は除く
        prompts = [fewshot_prompt(shots, b, src.sft.hint_chars) for _, b in arts]
        outs = generate(model, tok, prompts, src.eval.max_new_short, src)
        groups[gname] = [[h, o, score("B", h, b, o, src)] for (h, b), o in zip(arts, outs)]
        log.info("課題B(例つき) %s: 正解 %d/%d", gname, sum(c for _, _, c in groups[gname]), len(arts))
    save_result(run_dir, {"name": cfg.name, "model": src.model.base_name, "device": src.device,
                          "shots": [h for h, _ in shots], "groups": groups, "config": cfg.to_dict()})
    log.info("%s 終了(%.1f分)", cfg.name, (time.time() - t0) / 60)


def summary() -> None:
    """例つきの正解率を、グループ・番号の範囲ごとに表にし、SFT 後の正誤と比べる。"""
    base = load_results(results_dir_of(DEFAULT_CONFIG_DIR))
    sft = load_results(results_dir_of(SFT_CONFIG_DIR))
    if not base:
        raise ConfigError("結果がありません。先に --config で評価を回してください")
    keys = list(base)
    names = {k: base[k]["name"] for k in keys}
    print(f"例に使った条文(正解率から除く): {base[keys[0]]['shots']}")

    print("\n=== 事前学習のみ + 例 3 つ:課題B の正解率(95% の範囲)===")
    print(f"{'モデル':18s}" + "".join(f"{g:>24s}" for g in GROUPS))
    for k in keys:
        print(f"{names[k]:18s}" + "".join(f"{rate_line([c for _, _, c in base[k]['groups'][g]]):>24s}" for g in GROUPS))

    print("\n=== 番号の範囲ごとの正解率(全部のグループ)===")
    print(f"{'モデル':18s}" + "".join(f"{r:>16s}" for _, _, r in RANGES))
    for k in keys:
        rows = [(h, c) for g in GROUPS for h, _, c in base[k]["groups"][g]]
        cells = []
        for lo, hi, _ in RANGES:
            cs = [c for h, c in rows if lo <= head_number(h) <= hi]
            cells.append(f"{sum(cs):3d}/{len(cs):3d} {sum(cs) / len(cs) if cs else 0:4.0%}")
        print(f"{names[k]:18s}" + "".join(f"{c:>16s}" for c in cells))

    print("\n=== SFT学習 の条文:例つきの正誤(SFT 前)と、SFT 後の課題B の正誤 ===")
    print(f"{'モデル':18s}{'前○ 後○':>10s}{'前○ 後×':>10s}{'前× 後○':>10s}{'前× 後×':>10s}")
    for k in keys:
        if k not in sft:
            print(f"{names[k]:18s} SFT 後の結果なし")
            continue
        after = {h: c for h, _, c in sft[k]["groups"]["SFT学習"]}
        pairs = [(c, after[h]) for h, _, c in base[k]["groups"]["SFT学習"]]
        cnt = [sum(p == q for p in pairs) for q in [(True, True), (True, False), (False, True), (False, False)]]
        print(f"{names[k]:18s}" + "".join(f"{c:10d}" for c in cnt))


def main() -> None:
    """--config があれば 1 つのモデルで評価し、summary なら結果を表にする。"""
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
