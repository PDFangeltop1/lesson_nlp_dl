"""第4回 応用5:ROUGE は否定・当事者の取り違えを見分けられるか
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson4_q5_rouge_negation.py
※ 学習するパラメータがないので train_phase は省略し、評価(val_phase)と表示(visualize)だけにしている。
※ 日本語の分かち書きは手で行い、空白区切りの単語列にしている(ライブラリは使わない)。
"""
from collections import Counter

# ==================== 設定 ====================
NGRAM_SIZES = [1, 2]   # ROUGE-N で使う N
REFERENCE = "被告 は 原告 に 対し 金 100万 円 を 支払え 。 原告 の その他 の 請求 を 棄却 する 。"
CANDIDATES = {
    "正しい要約":        "被告 は 原告 に 対し 金 100万 円 を 支払え 。 その他 の 請求 は 棄却 する 。",
    "結論が逆(棄却)":    "原告 の 請求 を いずれ も 棄却 する 。 被告 は 原告 に 対し 支払う 義務 を 負わ ない 。",
    "当事者が逆":        "原告 は 被告 に 対し 金 100万 円 を 支払え 。 被告 の その他 の 請求 を 棄却 する 。",
    "金額が違う":        "被告 は 原告 に 対し 金 1000万 円 を 支払え 。 原告 の その他 の 請求 を 棄却 する 。",
}

# ==================== ROUGE ====================
def ngrams(tokens, n):
    """n-gram の出現回数を数える"""
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

def f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)

def rouge_n(ref, cand, n):
    """ROUGE-N の F1"""
    r, c = ngrams(ref, n), ngrams(cand, n)
    overlap = sum((r & c).values())
    return f1(overlap / max(sum(c.values()), 1), overlap / max(sum(r.values()), 1))

def lcs_len(a, b):
    """最長共通部分列の長さ(動的計画法)"""
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    return dp[len(a)][len(b)]

def rouge_l(ref, cand):
    """ROUGE-L の F1"""
    l = lcs_len(ref, cand)
    return f1(l / len(cand), l / len(ref))

# ==================== 各フェーズ ====================
def val_phase():
    """各候補要約の ROUGE を計算する"""
    ref = REFERENCE.split()
    results = {}
    for name, text in CANDIDATES.items():
        cand = text.split()
        scores = {f"R-{n}": rouge_n(ref, cand, n) for n in NGRAM_SIZES}
        scores["R-L"] = rouge_l(ref, cand)
        results[name] = scores
    return results

def visualize(results):
    """表で表示する"""
    print("正解:", REFERENCE.replace(" ", ""))
    cols = list(next(iter(results.values())).keys())
    print(f"\n{'候補':<16}" + "".join(f"{c:>7}" for c in cols))
    for name, s in results.items():
        print(f"{name:<16}" + "".join(f"{s[c]:7.3f}" for c in cols))
    print()
    for name, text in CANDIDATES.items():
        print(f"{name}: {text.replace(' ', '')}")

# ==================== 実行 ====================
def main():
    results = val_phase()
    visualize(results)

if __name__ == "__main__":
    main()
