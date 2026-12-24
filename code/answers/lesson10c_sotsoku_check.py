"""補講10c の材料:総則(100〜174 条)が物権(175〜249 条)より課題B で覚えやすいのはなぜか、を 3 つの観点で確かめる(モデルを使わない)。

lesson10c_b_fewshot.py で、事前学習のみの版は条番号をほぼ知らなかった(0〜2%)。そこで、事前学習以外の説明を確かめる。
1. 冒頭の紛らわしさ:冒頭の数文字が同じ条文が、ほかに何条あるか(多いほど、冒頭 15 字から番号を決めにくい)
2. 間違い方:不正解のうち、正しい番号の ±5 以内を答えた割合(物権は「隣と取り違える」のか)
3. 数字の確かさ:モデルごとに、2 つの範囲の正解率の 95% の範囲が重なるか(重なっても「差がない」とは言えないので、4 の検定も見る)
4. 並べ替え検定:条文ごとに 8 モデルの平均正解率を出し、ラベルを入れ替えて、差が偶然で出る確率を出す
   (a) 総則 100〜174 と物権 175〜249(結果を見てから選んだ比べ方)
   (b) 先に決めた比べ方:5 つの編の正解率のばらつき(全部の SFT学習 の条文)
5. 条番号の形:物権を「第百…」(175〜199)と「第二百…」(200〜249)に分ける
6. 冒頭の言葉の珍しさ:冒頭 15 字の文字 2-gram が、ほかの条文の本文にどれだけ出るか(少ないほど珍しい)
7. SFT で見た回数:条文の冒頭が、SFT の学習データの何例に出るか(課題A の答え・課題B の手がかり・課題D の文脈や手がかり)
あわせて、本文の長さの分布も比べる。

実行方法:review_nlp_dl フォルダで(先に lesson10c_b_full.py を回しておく。学習データを作り直すので数十秒)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10c_sotsoku_check.py
"""
from __future__ import annotations

import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))             # code/ を足す(common を読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lesson10c_b_full の関数を使うため
from common.paths import CONFIGS_DIR, path_of  # noqa: E402
from common.config import load_config, results_dir_of  # noqa: E402
from common.results import load_results  # noqa: E402
from common.cfg.legal_sft import build_sft_data_abcd, task_kind  # noqa: E402
from lesson10c_b_full import GROUPS, NEAR, PARTS, head_number, out_number, part_of, wilson  # noqa: E402

COMPARE = [(100, 174, "総則 100〜174"), (175, 249, "物権 175〜249")]  # 比べる 2 つの範囲(どちらも 3 桁の番号)
PREFIX_LENS = [3, 5]                                                 # 冒頭の何文字が同じなら「似ている」とみなすか
CONFUSABLE = 5                                                       # 冒頭 5 字が同じ条文がこの数以上なら「紛らわしい」
N_PERM = 100000                                                      # 並べ替え検定の回数
SEED = 0                                                             # 並べ替え検定の乱数
FORM_SPLIT = [(100, 174, "総則 100〜174(第百…)"), (175, 199, "物権 175〜199(第百…)"), (200, 249, "物権 200〜249(第二百…)")]


def perm_test_two(a: list[float], b: list[float]) -> tuple[float, float]:
    """2 つの組の平均の差と、ラベルを入れ替えたときに同じ以上の差が出る割合(両側の p 値)。"""
    diff = statistics.mean(a) - statistics.mean(b)
    pool, rng, hit = a + b, random.Random(SEED), 0
    for _ in range(N_PERM):
        rng.shuffle(pool)
        hit += abs(statistics.mean(pool[:len(a)]) - statistics.mean(pool[len(a):])) >= abs(diff) - 1e-12
    return diff, hit / N_PERM


def spread(groups: list[list[float]]) -> float:
    """組ごとの平均のばらつき(組の大きさで重みをつけた、全体の平均からのずれの 2 乗の和)。"""
    allv = [v for g in groups for v in g]
    m = statistics.mean(allv)
    return sum(len(g) * (statistics.mean(g) - m) ** 2 for g in groups)


def perm_test_groups(groups: list[list[float]]) -> float:
    """組のラベルを入れ替えたときに、今以上のばらつきが出る割合(p 値)。"""
    obs, pool, sizes, rng, hit = spread(groups), [v for g in groups for v in g], [len(g) for g in groups], random.Random(SEED), 0
    for _ in range(N_PERM // 10):                                    # 組が多いと遅いので 1 万回
        rng.shuffle(pool)
        cut, gs = 0, []
        for n in sizes:
            gs.append(pool[cut:cut + n]); cut += n
        hit += spread(gs) >= obs - 1e-12
    return hit / (N_PERM // 10)


def in_range(head: str, lo: int, hi: int) -> bool:
    """条番号が lo〜hi に入るか。"""
    return lo <= head_number(head) <= hi


def main() -> None:
    """3 つの観点の表を表示する。"""
    sft = load_results(results_dir_of(CONFIGS_DIR / "lesson10c" / "b_full"))
    keys = list(sft)
    src = load_config(path_of(sft[keys[0]]["config"]["source_config"]))[0]
    data = build_sft_data_abcd(src)
    all_arts = [(h, b) for g in GROUPS for h, b in data["groups"][g]]          # 全部の 567 条
    train = dict(data["groups"]["SFT学習"])

    def same_prefix(body: str, n: int) -> int:
        """冒頭 n 字が同じ条文が、自分のほかに何条あるか(全部の条文で数える)。"""
        return sum(b[:n] == body[:n] for _, b in all_arts) - 1

    print("=== 1. 冒頭の紛らわしさと本文の長さ(SFT学習 の条文)===")
    print(f"{'範囲':16s}{'条':>4s}" + "".join(f"{f'冒頭{n}字が同じ条(平均)':>20s}" for n in PREFIX_LENS)
          + f"{'5字が同じ条が' + str(CONFUSABLE) + '以上':>18s}{'長さ(中央値)':>12s}")
    for lo, hi, label in COMPARE:
        hs = [h for h in train if in_range(h, lo, hi)]
        cells = "".join(f"{statistics.mean(same_prefix(train[h], n) for h in hs):20.1f}" for n in PREFIX_LENS)
        conf = sum(same_prefix(train[h], 5) >= CONFUSABLE for h in hs)
        print(f"{label:16s}{len(hs):4d}{cells}{conf:>12d}/{len(hs):<5d}{statistics.median(len(train[h]) for h in hs):12.0f}")

    print(f"\n--- 冒頭 5 字が同じ条文が {CONFUSABLE} 以上か未満かで分けた、正解率(8 モデルの平均、SFT学習 の全部の条文)---")
    rows = {h: [dict((r[0], r[2]) for r in sft[k]["groups"]["SFT学習"])[h] for k in keys] for h in train}
    for name, cond in [("紛らわしい", lambda h: same_prefix(train[h], 5) >= CONFUSABLE),
                       ("紛らわしくない", lambda h: same_prefix(train[h], 5) < CONFUSABLE)]:
        for lo, hi, label in [(1, 9999, "全部")] + COMPARE:
            hs = [h for h in train if cond(h) and in_range(h, lo, hi)]
            if hs:
                print(f"{name:10s} {label:14s} {len(hs):4d} 条  {statistics.mean(sum(rows[h]) / len(keys) for h in hs):5.0%}")

    print(f"\n=== 2. 間違い方:不正解のうち、正しい番号の ±{NEAR} 以内を答えた割合(SFT学習)===")
    print(f"{'モデル':18s}" + "".join(f"{label:>18s}" for _, _, label in COMPARE))
    for k in keys:
        cells = []
        for lo, hi, _ in COMPARE:
            wrong = [(h, o) for h, o, c in sft[k]["groups"]["SFT学習"] if not c and in_range(h, lo, hi)]
            near = sum(out_number(o) is not None and abs(out_number(o) - head_number(h)) <= NEAR for h, o in wrong)
            cells.append(f"{near:3d}/{len(wrong):3d} {near / len(wrong) if wrong else 0:4.0%}")
        print(f"{sft[k]['name']:18s}" + "".join(f"{c:>18s}" for c in cells))

    print("\n=== 3. 数字の確かさ:正解率と 95% の範囲(SFT学習)===")
    print(f"{'モデル':18s}" + "".join(f"{label:>22s}" for _, _, label in COMPARE) + "   範囲")
    for k in keys:
        cells, bands = [], []
        for lo, hi, _ in COMPARE:
            cs = [c for h, _, c in sft[k]["groups"]["SFT学習"] if in_range(h, lo, hi)]
            a, b = wilson(sum(cs), len(cs))
            bands.append((a, b))
            cells.append(f"{sum(cs):2d}/{len(cs):2d} {sum(cs) / len(cs):4.0%}({a:3.0%}〜{b:3.0%})")
        overlap = bands[0][0] <= bands[1][1] and bands[1][0] <= bands[0][1]
        print(f"{sft[k]['name']:18s}" + "".join(f"{c:>22s}" for c in cells) + ("   重なる" if overlap else "   重ならない"))

    print("\n=== 4. 並べ替え検定(条文ごとに 8 モデルの平均正解率を出して比べる。SFT学習)===")
    mean_acc = {h: sum(v) / len(v) for h, v in rows.items()}
    sel = [[mean_acc[h] for h in train if in_range(h, lo, hi)] for lo, hi, _ in COMPARE]
    d, pv = perm_test_two(*sel)
    print(f"(a) 総則 100〜174 と物権 175〜249(結果を見てから選んだ比べ方): 差 {d:+.1%}  p = {pv:.3f}({N_PERM} 回)")
    parts = [[mean_acc[h] for h in train if part_of(h) == name] for _, _, name in PARTS]
    print("(b) 先に決めた比べ方:5 つの編 " + "  ".join(f"{name[3:]} {statistics.mean(g):.0%}({len(g)}条)" for (_, _, name), g in zip(PARTS, parts)))
    print(f"    編の正解率のばらつきが偶然で出る確率 p = {perm_test_groups(parts):.3f}({N_PERM // 10} 回)")

    print("\n=== 5. 条番号の形(8 モデルの平均、SFT学習)===")
    for lo, hi, label in FORM_SPLIT:
        hs = [h for h in train if in_range(h, lo, hi)]
        print(f"{label:22s} {len(hs):3d} 条  {statistics.mean(mean_acc[h] for h in hs):5.0%}")

    print("\n=== 6. 冒頭の言葉の珍しさ(冒頭 15 字の文字 2-gram が、全部の条文の本文の何条に出るか。小さいほど珍しい)===")
    hc = src.sft.hint_chars
    df = {}
    for _, b in all_arts:
        for g in {b[i:i + 2] for i in range(len(b) - 1)}:
            df[g] = df.get(g, 0) + 1
    rare = {h: statistics.mean(math.log(len(all_arts) / df[train[h][i:i + 2]]) for i in range(min(hc, len(train[h])) - 1))
            for h in train}                                          # 2-gram の珍しさ(IDF)の平均。大きいほど珍しい
    for lo, hi, label in COMPARE:
        hs = [h for h in train if in_range(h, lo, hi)]
        print(f"{label:16s} 珍しさの平均 {statistics.mean(rare[h] for h in hs):.2f}")
    order = sorted(train, key=rare.get)
    q = len(order) // 4
    print("珍しさで 4 つに分けた正解率(左ほどありふれた冒頭):" + "  ".join(
        f"{statistics.mean(mean_acc[h] for h in order[i * q:(i + 1) * q if i < 3 else None]):.0%}" for i in range(4)))
    common = [h for h in train if rare[h] <= statistics.median(rare.values())]
    for name, hs in [("珍しさが中央値以下", common), ("珍しさが中央値より上", [h for h in train if h not in common])]:
        cells = [f"{label} {statistics.mean(mean_acc[h] for h in hs if in_range(h, lo, hi)):.0%}({sum(in_range(h, lo, hi) for h in hs)}条)"
                 for lo, hi, label in COMPARE]
        print(f"{name:12s} " + "  ".join(cells))

    print("\n=== 7. SFT で見た回数(条文の冒頭 hint_chars 字が、SFT の学習データの何例のプロンプトか答えに出るか)===")
    kinds = ["A", "B", "C", "D有", "D無"]
    seen = {h: {k: 0 for k in kinds} for h in train}
    for p, a in data["train"]:
        k, text = task_kind(p, a, src), p + a
        for h, b in train.items():
            if b[:hc] in text:
                seen[h][k] += 1
    total = {h: sum(v.values()) for h, v in seen.items()}
    for lo, hi, label in COMPARE:
        hs = [h for h in train if in_range(h, lo, hi)]
        print(f"{label:16s} {len(hs)} 条  回数の平均 {statistics.mean(total[h] for h in hs):.1f}("
              + "  ".join(f"{k} {statistics.mean(seen[h][k] for h in hs):.1f}" for k in kinds)
              + f")  正解率 {statistics.mean(mean_acc[h] for h in hs):.0%}")
    print("回数ごとの正解率(全 420 条):" + "  ".join(
        f"{v}回 {statistics.mean(mean_acc[h] for h in train if total[h] == v):.0%}({sum(total[h] == v for h in train)}条)"
        for v in sorted(set(total.values()))))
    for lo, hi, label in COMPARE:
        print(f"{label:16s} 回数ごと:" + "  ".join(
            f"{v}回 {statistics.mean(mean_acc[h] for h in hs):.0%}({len(hs)}条)"
            for v in sorted(set(total.values())) if (hs := [h for h in train if in_range(h, lo, hi) and total[h] == v])))


if __name__ == "__main__":
    main()
