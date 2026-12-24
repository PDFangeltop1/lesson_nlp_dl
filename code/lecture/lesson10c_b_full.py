"""補講10c の追加:課題B(本文の冒頭 → 条番号)を、30 問ではなく全部の条文で解かせて、覚えた条文を比べる(学習はしない。評価だけ)。

補講10b・10c でマスクありの SFT をした 8 つのモデルを読み込み、SFT学習 420・SFT未使用 105・未学習 42 の全部の条文で課題B を解かせる。
- 1 つのモデルの評価:条文ごとの出力と正誤を保存する。確認として、補講10c の 30 問の出力と一致するかを見る
- まとめ:モデルごとの正解率(95% の範囲つき)、モデルどうしで覚えた条文の重なり、覚えやすい条文の特徴

実行方法:review_nlp_dl フォルダで(オープンモデルの評価は、1 回の実行で 1 つの設定だけ。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10c_b_full.py --config dir_lesson_nlp_dl/configs/lesson10c/b_full/2_llmjp_440m.yaml
        # 1 つのモデルで評価して保存(MPS で数分、CPU で十数分)
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson10c_b_full.py summary
        # 保存した全部の結果を表にする(数十秒。学習データを作り直して特徴を数えるため)

YAML の source_config は、学習に使った YAML。データの作り方・モデルの場所・デバイスはそこから読む(同じデータを作り直すため)。
"""
from __future__ import annotations

import logging
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import ConfigError, load_config, results_dir_of, setup  # noqa: E402
from common.results import load_results, save_result  # noqa: E402
from common.cfg.legal_sft import build_sft_data_abcd, task_b, task_kind  # noqa: E402
from common.cfg.open_lm import init_device, load_model, load_tokenizer, generate  # noqa: E402
from common.cfg.legal_eval import HEAD_RE, score  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)

# --- コードの仕組みそのもの(設定ではないのでコードに書く)---
DEFAULT_CONFIG_DIR = CONFIGS_DIR / "lesson10c" / "b_full"   # まとめのモードで、結果の場所を知るために読む YAML のフォルダ
GROUPS = ["SFT学習", "SFT未使用", "未学習"]              # 課題B を解かせる条文のグループ
Z95 = 1.96                                                # 95% の範囲に使う正規分布の値
# 民法の編の境目(条の番号の範囲)。覚えやすさを編ごとに見る
PARTS = [(1, 174, "第1編 総則"), (175, 398, "第2編 物権"), (399, 724, "第3編 債権"), (725, 881, "第4編 親族"), (882, 1050, "第5編 相続")]
NUM_IN_HINT = re.compile(r"第[一二三四五六七八九十百千]+条")   # 冒頭(ヒント)の中の条番号(近道の疑いを調べる)
OTHER_REF = re.compile(r"前[一二三]?条|次条|同条|第[一二三四五六七八九十百千]+$")   # 番号を直接書かない参照と、15 字で切れた番号(「第七百」など)
NEAR = 5                                                   # 条番号が「近い」とみなす差(近道の疑いを調べる)
KANJI_VALUE = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def head_number(head: str) -> int:
    """条番号(例:第五百四十一条の二)の、枝番号を除いた番号を整数にする(例:541)。"""
    s = head[1:].split("条")[0]
    n, cur = 0, 0
    for ch in s:
        if ch in KANJI_VALUE:
            cur = KANJI_VALUE[ch]
        else:
            n += (cur or 1) * {"十": 10, "百": 100, "千": 1000}[ch]
            cur = 0
    return n + cur


def part_of(head: str) -> str:
    """条番号が民法のどの編かを返す。"""
    n = head_number(head)
    return next(name for lo, hi, name in PARTS if lo <= n <= hi)


def hint_kind(hint: str) -> str:
    """冒頭(ヒント)に条番号が入っているかで、条文を3つに分ける。"""
    if NUM_IN_HINT.search(hint):
        return "第…条が入る"
    return "前条など(前条・同条…)" if OTHER_REF.search(hint) else "条番号が入らない"


def out_number(out: str) -> int | None:
    """出力の最初の条番号を整数にする(条番号がなければ None)。"""
    m = HEAD_RE.search(out)
    return head_number(m.group(0)) if m else None


def wilson(k: int, n: int) -> tuple[float, float]:
    """正解 k / n 問の正解率の 95% の範囲(Wilson の方法。0% や 100% の近くでも範囲がはみ出さない)。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + Z95 ** 2 / (2 * n)) / (1 + Z95 ** 2 / n)
    w = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2)) / (1 + Z95 ** 2 / n)
    return max(0.0, c - w), min(1.0, c + w)


def run_one(cfg, run_dir: Path) -> None:
    """1 つのモデルで、全部の条文の課題B を解かせて、条文ごとの出力と正誤を保存する。"""
    src, _ = load_config(path_of(cfg.source_config))
    init_device(src)
    t0 = time.time()
    data = build_sft_data_abcd(src)                                # 学習のときと同じデータを作り直す
    tok = load_tokenizer(src.model.base_name, src)
    save_dir = path_of(src.paths.models_dir) / src.save_dir
    if not (save_dir / "config.json").exists():
        raise ConfigError(f"学習済みのモデルがありません: {save_dir}")
    model = load_model(str(save_dir), src).eval()
    log.info("モデルを読み込みました: %s", save_dir)

    groups = {}
    for gname in GROUPS:
        arts = data["groups"][gname]
        outs = generate(model, tok, [task_b(h, b, src)[0] for h, b in arts], src.eval.max_new_short, src)
        groups[gname] = [[h, o, score("B", h, b, o, src)] for (h, b), o in zip(arts, outs)]
        log.info("課題B %s: 正解 %d/%d", gname, sum(c for _, _, c in groups[gname]), len(arts))

    # 確認:補講10c の評価(各グループの最初の 30 問)の出力と一致するか(同じデータ・同じモデルになっているか)
    old = load_results(path_of(src.paths.results_dir))[Path(cfg.source_config).stem]["result"]["outputs"]
    check = {}
    for gname in GROUPS:
        prev = old[f"B/{gname}"]
        check[gname] = [sum(o == p for (_, o, _), p in zip(groups[gname], prev)), len(prev)]
        log.info("確認:補講10c の B/%s の出力と一致 %d/%d", gname, *check[gname])
        if check[gname][0] < check[gname][1]:
            log.warning("一致しない出力があります(計算の揺れか、データ・モデルの違い)")
    save_result(run_dir, {"name": cfg.name, "model": src.model.base_name, "device": src.device,
                          "groups": groups, "check_10c": check, "config": cfg.to_dict()})
    log.info("%s 終了(%.1f分)", cfg.name, (time.time() - t0) / 60)


def rate_line(rows: list) -> str:
    """[正誤, ...] のリストを「正解数/問題数 正解率(95% の範囲)」の文字列にする。"""
    k, n = sum(rows), len(rows)
    lo, hi = wilson(k, n)
    return f"{k:3d}/{n:3d} {k / n if n else 0:4.0%}({lo:3.0%}〜{hi:3.0%})"


def features(data: dict, cfg) -> dict:
    """SFT学習 の条文ごとに、覚えやすさに関わりそうな特徴を数える。"""
    hc = cfg.sft.hint_chars
    d_prompts = [(p, task_kind(p, a, cfg)) for p, a in data["train"] if p.startswith("条文 ")]
    feats = {}
    for h, b in data["groups"]["SFT学習"]:
        ctx = sum(f"{h} {b}\n" in p for p, _ in d_prompts)           # 課題D の文脈に並んだ回数(D有 の答えを含む)
        neg = sum(k == "D無" and f"「{b[:hc]}」" in p for p, k in d_prompts)   # D無 の質問に冒頭が出た回数
        feats[h] = {"長さ": len(b), "編": part_of(h), "枝番号": "の" in h, "文脈に出た回数": ctx, "D無の質問": neg > 0,
                    "冒頭": b[:hc], "冒頭の条番号": hint_kind(b[:hc])}
    return feats


def summary() -> None:
    """保存した全部の結果を読んで、正解率・重なり・覚えやすい条文の特徴を表示する。"""
    results = load_results(results_dir_of(DEFAULT_CONFIG_DIR))
    if not results:
        raise ConfigError("結果がありません。先に --config で評価を回してください")
    names = {k: r["name"] for k, r in results.items()}
    first = next(iter(results.values()))
    src, _ = load_config(path_of(first["config"]["source_config"]))
    data = build_sft_data_abcd(src)                                # 学習データ(どのモデルも同じ。下で条文の並びが同じことを確かめる)
    for k, r in results.items():
        for gname in GROUPS:
            if [h for h, _, _ in r["groups"][gname]] != [h for h, _ in data["groups"][gname]]:
                raise ConfigError(f"{k} の {gname} の条文の並びが、作り直したデータと違います")

    print("=== 確認:補講10c の 30 問の出力と一致した数 ===")
    for k, r in results.items():
        print(f"{names[k]:18s} " + "  ".join(f"{g} {a}/{b}" for g, (a, b) in r["check_10c"].items()))

    print("\n=== 課題B の正解率(正解数/問題数 正解率(95% の範囲))===")
    print(f"{'モデル':18s}" + "".join(f"{g:>26s}" for g in GROUPS))
    for k, r in results.items():
        print(f"{names[k]:18s}" + "".join(f"{rate_line([c for _, _, c in r['groups'][g]]):>26s}" for g in GROUPS))

    keys = list(results)
    known = {k: {h for h, _, c in results[k]["groups"]["SFT学習"] if c} for k in keys}
    print("\n=== SFT学習 で覚えた条文の重なり(両方が正解した数 / どちらかが正解した数)===")
    print("(列の番号は、行のモデルの番号と同じ)")
    print(f"{'':22s}" + "".join(f"{f'({i + 1})':>12s}" for i in range(len(keys))))
    for a in keys:
        print(f"({keys.index(a) + 1}) {names[a]:18s}" + "".join(f"{len(known[a] & known[b]):>5d}/{len(known[a] | known[b]):<6d}" for b in keys))

    heads = [h for h, _ in data["groups"]["SFT学習"]]
    n_models = {h: sum(h in known[k] for k in keys) for h in heads}
    print(f"\n=== SFT学習 の条文を、正解したモデルの数で分ける({len(keys)} モデル)===")
    cnt = Counter(n_models.values())
    print("  ".join(f"{m}個: {cnt.get(m, 0)}条" for m in range(len(keys) + 1)))

    feats = features(data, src)
    print("\n=== SFT学習 の条文の特徴ごとの正解率(全モデルの平均。条文の数)===")
    tables = {
        "長さ": lambda f: "1) 〜50字" if f["長さ"] <= 50 else "2) 51字〜",   # 本文は max_body_chars(100 字)で切ってある
        "編": lambda f: f["編"],
        "枝番号": lambda f: "枝番号あり" if f["枝番号"] else "枝番号なし",
        "文脈に出た回数": lambda f: f"{min(f['文脈に出た回数'], 4)}回" + ("以上" if f["文脈に出た回数"] >= 4 else ""),
        "D無の質問": lambda f: "D無 の質問に出た" if f["D無の質問"] else "D無 の質問に出ない",
        "冒頭の条番号": lambda f: f["冒頭の条番号"],
    }
    print("(右の列は、モデルごとの正解率。順番は (1)〜(" + f"{len(keys)}) = " + "、".join(names[k] for k in keys) + ")")
    for title, fn in tables.items():
        print(f"[{title}]")
        bins = {}
        for h in heads:
            bins.setdefault(fn(feats[h]), []).append(h)
        for b in sorted(bins):
            hs = bins[b]
            per = "".join(f"{sum(h in known[k] for h in hs) / len(hs):5.0%}" for k in keys)
            print(f"  {b:16s}{len(hs):4d}条  平均 {sum(n_models[h] for h in hs) / (len(hs) * len(keys)):4.0%}  | {per}")

    print(f"\n=== 多くのモデルが正解した SFT学習 の条文(正解したモデルの数が多い順、{len(keys) - 2} 個以上)===")
    for h in sorted(heads, key=lambda h: -n_models[h]):
        if n_models[h] < len(keys) - 2:
            break
        f = feats[h]
        print(f"{n_models[h]}個 {h:14s} {f['長さ']:4d}字 文脈{f['文脈に出た回数']}回  「{f['冒頭']}」")

    shortcut_report(results, data, src, names)

    print("\n=== SFT未使用・未学習 で正解した条文(SFT で見ていないのに答えられた)===")
    for k, r in results.items():
        for gname in GROUPS[1:]:
            for h, o, c in r["groups"][gname]:
                if c:
                    print(f"{names[k]:18s} {gname:6s} {h}  出力: {o[:30]}")


def shortcut_report(results: dict, data: dict, cfg, names: dict) -> None:
    """近道の疑い:冒頭に条番号(第…条)が入る条文で、出力がその条番号の近くになっているかを数える。"""
    hc = cfg.sft.hint_chars
    body = {h: b for g in GROUPS for h, b in data["groups"][g]}
    print(f"\n=== 近道の疑い:冒頭に「第…条」が入る条文(出力の条番号が、答え・冒頭の条番号から ±{NEAR} 以内か)===")
    print("見ていない = SFT未使用 + 未学習(SFT で見ていないので、覚えて答えることはできない)")
    print(f"{'モデル':18s}{'グループ':8s}{'冒頭':14s}{'問':>5s}{'正解':>6s}{'答えの近く(不正解)':>14s}{'冒頭の番号の近く(不正解)':>16s}")
    for k, r in results.items():
        for gname, gs in [("SFT学習", ["SFT学習"]), ("見ていない", GROUPS[1:])]:
            rows = [(h, o, c) for g in gs for h, o, c in r["groups"][g]]
            for kind in ["第…条が入る", "条番号が入らない"]:
                sel = [(h, o, c) for h, o, c in rows if hint_kind(body[h][:hc]) == kind]
                near_ans = near_hint = 0
                for h, o, c in sel:
                    n = out_number(o)
                    if n is None:
                        continue
                    near_ans += (not c) and abs(n - head_number(h)) <= NEAR
                    m = NUM_IN_HINT.search(body[h][:hc])
                    near_hint += (not c) and bool(m) and abs(n - head_number(m.group(0))) <= NEAR
                tot = max(len(sel), 1)
                hint_col = f"{near_hint / tot:16.0%}" if kind == "第…条が入る" else f"{'-':>16s}"
                print(f"{names[k]:18s}{gname:8s}{kind:14s}{len(sel):5d}{sum(c for _, _, c in sel) / tot:6.0%}"
                      f"{near_ans / tot:14.0%}{hint_col}")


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
