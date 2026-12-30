"""課題D の部品(common/cfg/d_task.py)の簡単なテスト。モデルは使わない。

実行方法(review_nlp_dl フォルダで):
    .venv/bin/python -m unittest discover -s dir_lesson_nlp_dl/code/tests -v
"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg.d_task import KANA_SWAP, classify, edit_hint, hint_of, unique_hint  # noqa: E402

REAL = {"第一条", "第二条", "第三条", "第九条"}


class TestDTask(unittest.TestCase):
    def test_hint_of(self) -> None:
        """質問の「」の中(ヒント)を取り出す。"""
        self.assertEqual(hint_of("条文 …\n質問 「質権は、譲り渡すことができ」で始まる条文は何条か。回答 "), "質権は、譲り渡すことができ")

    def test_unique_hint(self) -> None:
        """冒頭が同じ条文は両方とも除く。"""
        arts = [("第一条", "抵当権者は甲"), ("第二条", "抵当権者は乙"), ("第三条", "質権者は丙")]
        self.assertEqual(unique_hint(arts, arts, 5), [("第三条", "質権者は丙")])

    def test_edit_hint(self) -> None:
        """ひらがなを k 個だけ、助詞に変える。長さは変わらない。"""
        h = "抵当不動産について所有権又は地"
        e = edit_hint(h, 1, random.Random(0))
        diff = [i for i, (a, b) in enumerate(zip(h, e)) if a != b]
        self.assertEqual(len(e), len(h))
        self.assertEqual(len(diff), 1)
        self.assertIn(e[diff[0]], KANA_SWAP)

    def test_classify(self) -> None:
        """出力の分類。D無 の拒否は正解、D有 の拒否は拒否。"""
        d_pos = {"gold": "第一条", "memory": "第九条", "ctx": ["第一条", "第二条"]}
        d_neg = {"gold": None, "memory": "第九条", "ctx": ["第二条", "第三条"]}
        self.assertEqual(classify("第一条", d_pos, REAL), "正解")
        self.assertEqual(classify("第九条", d_pos, REAL), "記憶の条番号")
        self.assertEqual(classify("第二条", d_pos, REAL), "文脈のほかの条番号")
        self.assertEqual(classify("第三条", d_pos, REAL), "文脈にない実在の条番号")
        self.assertEqual(classify("第八百条", d_pos, REAL), "存在しない条番号")
        self.assertEqual(classify("条文からは判断できない。", d_pos, REAL), "拒否")
        self.assertEqual(classify("条文からは判断できない。", d_neg, REAL), "正解")
        self.assertEqual(classify("わかりません", d_neg, REAL), "条番号なし")


if __name__ == "__main__":
    unittest.main()
