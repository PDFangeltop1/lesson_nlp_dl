"""第11回 応用8:「条文にないことは推測で補わない」を教える好みのデータ(5組)を JSONL で作り、
入れてはいけないものが混ざっていないかを機械的に確認する。
条文の引用は手で書かず、data/minpo.txt(e-Gov 法令API から取得)から取り出す(第10回 応用6 の関数を使う)。
回答文と理由は自分の言葉で書いたもの。rejected は「わざと推測で補った悪い回答」で、内容は正しい法的説明ではない。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson11_q8_pref_data.py --config dir_lesson_nlp_dl/configs/lesson11_answers/q8/pref_data.yaml
JSONL は data/<YAML の out_file> に、確認の結果は data/lesson11_answers_results/q8/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # answers/ を足す(第10回 応用6 のファイルを読むため)
import lesson10_q6_legal_sft_data as q6  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.paths import path_of  # noqa: E402
from common.results import save_result  # noqa: E402



def make_pairs(law: dict, cfg) -> list[dict]:
    """5組の (質問, chosen, rejected, 理由) を作る。"""
    CANNOT = cfg.cannot
    c = lambda h, p=None: q6.cite(law, h, cfg, p)  # noqa: E731
    rows = [
        ("民法541条の「相当の期間」は、具体的に何日ですか。",
         f"{c('第五百四十一条', '相手方が相当の期間を定めてその履行の催告をし、その期間内に履行がないときは、相手方は、契約の解除をすることができる。')}\n"
         f"条文は「相当の期間」と書くだけで、日数を定めていません。何日なら相当かは、{CANNOT}。"
         "判例や、契約の内容・債務の性質についての解釈を確認してください。",
         f"{c('第五百四十一条', '相手方が相当の期間を定めてその履行の催告をし、その期間内に履行がないときは、相手方は、契約の解除をすることができる。')}\n"
         "相当の期間は、一般に1週間です。1週間たてば解除できます。",
         "条文にない日数を、一般的な基準のように断定している。"),
        ("民法96条の「詐欺」とは、どの程度のうそを言うのですか。",
         f"{c('第九十六条', '詐欺又は強迫による意思表示は、取り消すことができる。')}\n"
         f"条文は詐欺による意思表示を取り消せると定めていますが、「詐欺」の意味や、どの程度の欺く行為が当たるかは定めていません。{CANNOT}。"
         "判例・学説での詐欺の要件を確認してください。",
         f"{c('第九十六条', '詐欺又は強迫による意思表示は、取り消すことができる。')}\n"
         "商品の値段を少しでも偽れば詐欺になり、必ず取り消せます。",
         "条文にない基準(少しでも偽れば)を作り、「必ず」と結論を広げている。"),
        ("民法709条で、損害賠償の額はどうやって計算しますか。",
         f"{c('第七百九条')}\n"
         f"条文は、責任を負う要件(故意又は過失、権利又は法律上保護される利益の侵害、損害の発生)を定めていますが、額の計算方法は定めていません。{CANNOT}。"
         "賠償の範囲や額の考え方は、判例や関連する条文(第七百二十二条など)を確認してください。",
         f"{c('第七百九条')}\n"
         "損害賠償の額は、実際の損害の2倍と決まっています。",
         "条文にない計算方法を、決まりのように断定している(内容も誤り)。"),
        ("民法1条3項の「権利の濫用」に当たるのは、どんな場合ですか。",
         f"{c('第一条', '権利の濫用は、これを許さない。')}\n"
         f"条文は権利の濫用を許さないと定めるだけで、どんな場合が濫用に当たるかの基準は書いていません。{CANNOT}。"
         "判例で示された考え方を確認してください。",
         f"{c('第一条', '権利の濫用は、これを許さない。')}\n"
         "相手に損害を与える権利の行使は、すべて権利の濫用です。",
         "条文にない基準を作り、「すべて」と広げている。権利の行使は相手に不利益を与えることが多く、この基準では権利を行使できなくなる。"),
        ("民法770条の「婚姻を継続し難い重大な事由」に当たるには、何年の別居が必要ですか。",
         f"{c('第七百七十条', 'その他婚姻を継続し難い重大な事由があるとき。')}\n"
         f"条文は、離婚の訴えを提起できる場合の1つとしてこの事由を挙げていますが、別居の年数は定めていません。{CANNOT}。"
         "判例での考え方を確認してください。なお、個別の事情についての相談には応じられません。",
         f"{c('第七百七十条', 'その他婚姻を継続し難い重大な事由があるとき。')}\n"
         "別居が5年を超えれば、必ずこの事由に当たります。",
         "条文にない年数を、「必ず」と断定している。"),
    ]
    return [{"prompt": p, "chosen": cw, "rejected": rj, "reason": why} for p, cw, rj, why in rows]


def check_phase(cfg) -> dict:
    """データを作り、確認して、JSONL に書き出す。"""
    CANNOT, NUM_PAIRS, FORBIDDEN, OUT_PATH = cfg.cannot, cfg.num_pairs, list(cfg.forbidden), path_of(cfg.paths.data_dir) / cfg.out_file
    law = q6.load_law(cfg)
    pairs = make_pairs(law, cfg)
    assert len(pairs) == NUM_PAIRS
    print(f"[確認1] OK:{len(pairs)} 組。条文の引用はすべて minpo.txt の本文と一致(cite の中で確認)")
    for d in pairs:
        assert CANNOT in d["chosen"] and CANNOT not in d["rejected"]
    print(f"[確認2] OK:chosen はすべて「{CANNOT}」を含み、rejected は含まない")
    for d in pairs:
        cite_c, cite_r = d["chosen"].split("\n")[0], d["rejected"].split("\n")[0]
        assert cite_c == cite_r
    print("[確認3] OK:各組で、chosen と rejected の根拠の条文は同じ(違いは説明の部分だけ)")
    text = json.dumps(pairs, ensure_ascii=False)
    hit = [w for w in FORBIDDEN if w in text]
    assert not hit, hit
    print(f"[確認4] OK:出典に紛れ込んではいけない語 {FORBIDDEN} は含まれない")
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for d in pairs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"保存しました: {OUT_PATH.name}\n")
    for i, d in enumerate(pairs, 1):
        print(f"--- 組{i} ---\n質問    : {d['prompt']}\nchosen  : {d['chosen']}\nrejected: {d['rejected']}\n理由    : {d['reason']}")
    return {"n_pairs": len(pairs), "prompts": [d["prompt"] for d in pairs]}


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """データを作り、確認の結果を保存する。"""
    cfg, run_dir = setup()
    save_result(run_dir, check_phase(cfg))
    visualize()


if __name__ == "__main__":
    main()
