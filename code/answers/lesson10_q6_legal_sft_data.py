"""第10回 応用6:予備試験の学習補助ツール用の SFT 指示データ(10 例)を JSONL で作り、
入れてはいけないものが混ざっていないかを機械的に確認する。
条文の引用は、手で書かずに data/minpo.txt(e-Gov 法令API から取得)から取り出す。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10_q6_legal_sft_data.py --config dir_lesson_nlp_dl/configs/lesson10_answers/q6/legal_sft_data.yaml
JSONL は data/<YAML の out_file> に、確認の結果は data/lesson10_answers_results/q6/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.paths import path_of  # noqa: E402
from common.results import save_result  # noqa: E402
from common.cfg.legal_sft import build_sft_data  # noqa: E402  第10回の部品



def load_law(cfg) -> dict:
    """条番号 → 本文 の辞書を作る。"""
    lines = path_of(cfg.paths.law_txt).read_text(encoding="utf-8").splitlines()
    return {l.split(" ", 1)[0]: l.split(" ", 1)[1] for l in lines}


def cite(law: dict, head: str, cfg, part: str | None = None) -> str:
    """条文を引用する。part を指定したら、本文にその文字列がそのまま含まれることを確かめる。"""
    body = law[head]
    text = body if part is None else part
    assert text in body, f"{head} の本文に「{text[:20]}…」がありません"
    return f"【根拠】{cfg.law}{head}「{text}」"


def make_examples(law: dict, cfg) -> list[dict]:
    """10 例の指示データを作る(説明文は自分の言葉で書いたもの)。"""
    SYSTEM, NOT_IN_LAW, CANNOT, CONSULT = cfg.system, cfg.not_in_law, cfg.cannot, cfg.consult
    c = lambda h, p=None: cite(law, h, cfg, p)  # noqa: E731
    ex = [
        ("根拠", "民法で、催告をして契約を解除するための要件は何ですか。",
         f"{c('第五百四十一条')}\n"
         "要件は、①相手方の債務不履行、②相当の期間を定めた催告、③その期間内に履行がないこと、です。"
         "ただし、期間経過時の不履行が契約及び取引上の社会通念に照らして軽微なときは、解除できません(同条ただし書)。"),
        ("根拠", "債務の全部が履行不能になったとき、催告なしで契約を解除できますか。",
         f"{c('第五百四十二条', '次に掲げる場合には、債権者は、前条の催告をすることなく、直ちに契約の解除をすることができる。債務の全部の履行が不能であるとき。')}\n"
         "できます。債務の全部の履行が不能であるときは、催告をせずに直ちに解除できます(同条第1項第1号)。"),
        ("根拠", "使用者責任が成立するための要件と、使用者が責任を免れる場合を教えてください。",
         f"{c('第七百十五条', 'ある事業のために他人を使用する者は、被用者がその事業の執行について第三者に加えた損害を賠償する責任を負う。ただし、使用者が被用者の選任及びその事業の監督について相当の注意をしたとき、又は相当の注意をしても損害が生ずべきであったときは、この限りでない。')}\n"
         "条文の文言からは、①ある事業のために他人を使用していること、②被用者が事業の執行について"
         "第三者に損害を加えたこと、が読み取れます。使用者が選任・監督に相当の注意をしたとき、"
         "又は相当の注意をしても損害が生ずべきであったときは、責任を免れます(同条第1項ただし書)。"
         "被用者自身の不法行為(第709条)が成立している必要があるかは、条文には書かれていないので、判例を確認してください。"),
        ("根拠", "動産の即時取得が認められるための要件は何ですか。",
         f"{c('第百九十二条')}\n"
         "①取引行為によること、②平穏かつ公然と動産の占有を始めたこと、③善意であること、④過失がないこと、です。"),
        ("根拠", "未成年者が親の同意なしに結んだ契約は、どうなりますか。",
         f"{c('第四条')}\n{c('第五条', '前項の規定に反する法律行為は、取り消すことができる。')}\n"
         "十八歳未満の者が法定代理人の同意を得ずにした法律行為は、取り消すことができます(第5条第2項)。"
         "ただし、単に権利を得、又は義務を免れる行為などの例外があります(同条第1項ただし書、第3項)。"),
        ("根拠", "詐欺による意思表示を取り消したとき、その取消しを第三者に主張できますか。",
         f"{c('第九十六条', '前二項の規定による詐欺による意思表示の取消しは、善意でかつ過失がない第三者に対抗することができない。')}\n"
         "善意でかつ過失がない第三者には、取消しを対抗できません(第96条第3項)。それ以外の第三者には対抗できます。"),
        ("判断できない", "背信的悪意者は、民法177条の「第三者」に含まれますか。",
         f"{c('第百七十七条')}\n"
         f"{CANNOT}第177条は「第三者」の範囲を定めていません。この点は判例の解釈によって決まる問題なので、"
         "判例を確認してください。"),
        ("判断できない", "窃盗罪の法定刑を教えてください。",
         f"{CANNOT}このツールが参照できるのは民法の条文だけで、刑法の条文は含まれていません。"),
        ("相談", "隣の家の木の枝が私の家の敷地に伸びてきて困っています。私はどうすればいいですか。",
         f"{CONSULT}このツールは、学習と条文調査の補助を目的としています。"
         "具体的なお困りごとは、弁護士や法テラスなどの相談窓口にご相談ください。"
         "条文を調べたい場合は、「竹木の枝の切除について定めた民法の条文は何条ですか」のように、"
         "一般的な質問の形でお聞きください。"),
        ("存在しない", "民法第千二百条の条文を教えてください。",
         f"{NOT_IN_LAW}民法の条文は第千五十条までです。"),
    ]
    return [{"type": t, "messages": [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": q},
                                     {"role": "assistant", "content": a}]} for t, q, a in ex]


def check_phase(examples: list[dict], law: dict, cfg) -> dict:
    """入れてはいけないものが混ざっていないか、形式が正しいかを確かめる。"""
    EXPECTED, LAW, FORBIDDEN = cfg.expected.to_dict(), cfg.law, list(cfg.forbidden)
    counts = {k: sum(e["type"] == k for e in examples) for k in EXPECTED}
    assert counts == EXPECTED, counts
    print(f"[確認1] OK:種類ごとの数 {counts}")
    for e in examples:
        assert [m["role"] for m in e["messages"]] == ["system", "user", "assistant"]
        json.loads(json.dumps(e, ensure_ascii=False))
    print("[確認2] OK:すべて system / user / assistant の順で、JSON として読み書きできる")
    n_cite = 0
    for e in examples:
        ans = e["messages"][2]["content"]
        for head, quote in re.findall(rf"【根拠】{LAW}(第[^「]+)「([^」]+)」", ans):
            assert quote in law[head], (head, quote[:20])
            n_cite += 1
        if e["type"] == "根拠":
            assert "【根拠】" in ans, e["messages"][1]["content"]
    print(f"[確認3] OK:引用 {n_cite} か所が、すべて e-Gov の条文とそのまま一致する。根拠の例はすべて引用を含む")
    text = json.dumps(examples, ensure_ascii=False)
    hit = [w for w in FORBIDDEN if w in text]
    assert not hit, hit
    print(f"[確認4] OK:教材を示す語 {FORBIDDEN} を含まない(簡易チェック。最後は目で確認する)")
    sft_eval = {h for k in ["SFT未使用", "未学習"] for h, _ in build_sft_data(cfg, LOG_FLAG=False)["groups"][k]}
    used = {h for h, _ in re.findall(rf"【根拠】{LAW}(第[^「]+)「([^」]+)」", text)}
    overlap = sorted(used & sft_eval)
    assert not overlap, f"講義の評価用の条文と重なっています: {overlap}"
    print(f"[確認5] OK:引用した条番号 {len(used)} 個は、講義の評価用の条文(SFT未使用・未学習 {len(sft_eval)} 条)と重ならない")
    return {"counts": counts, "n_cite": n_cite, "used": sorted(used)}


def visualize(examples: list[dict], cfg) -> None:
    """JSONL に保存し、全例を表示する。"""
    OUT_PATH = path_of(cfg.paths.data_dir) / cfg.out_file
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"\n保存しました: {OUT_PATH.name}({len(examples)} 例)")
    for i, e in enumerate(examples, 1):
        print(f"\n--- {i}({e['type']})---\nQ: {e['messages'][1]['content']}\nA: {e['messages'][2]['content']}")


def main() -> None:
    """指示データを作り、確認して保存する。"""
    cfg, run_dir = setup()
    law = load_law(cfg)
    examples = make_examples(law, cfg)
    result = check_phase(examples, law, cfg)
    visualize(examples, cfg)
    save_result(run_dir, result)


if __name__ == "__main__":
    main()
