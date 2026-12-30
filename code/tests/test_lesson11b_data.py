"""補講11b のデータの準備(lesson11b_prepare_data.py)の部品のテスト。"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import Settings  # noqa: E402
from lecture.lesson11b_prepare_data import build_pairs, similar_article, split_chunks  # noqa: E402

SRC = Settings({"sft": {"q_prefix": "質問 ", "a_prefix": "回答 ", "eos": "\n", "hint_chars": 5, "refusal_d": "条文からは判断できない。"},
                "eval": {"match_chars": 10}})
CFG = Settings({"pref": {"num_ctx": 5, "sim_ngram": 2}})
KANJI = "一二三四五六七八九"
ARTS = [(f"第{a}十{b}条", f"{a}と{b}についての規定は、これを準用する。") for a in KANJI[1:] for b in KANJI[:5]]


class TestLesson11bData(unittest.TestCase):
    def test_similar_article(self):
        """一番似た別の条文を選び、冒頭が同じ条文は選ばない。"""
        t = ("第一条", "売主は、代金を請求することができる。")
        pool = [t, ("第二条", "売主は、代金を請求することができない。"), ("第三条", "買主は、代金を請求することができる。"), ("第四条", "相続は、死亡によって開始する。")]
        self.assertEqual(similar_article(t, pool, 2, 10)[0], "第三条")

    def test_build_pairs(self):
        """D有の rejected は答えのすぐ隣で、位置と前後が均等。D無の chosen は拒否。"""
        pairs = build_pairs(ARTS, ARTS, "train", random.Random(0), CFG, SRC)
        pos = [p for p in pairs if p["task"] == "D有"]
        self.assertEqual([sum(p["answer_pos"] == k for p in pos) for k in range(1, 6)], [8] * 5)
        self.assertEqual(sum(p["side"] for p in pos), 0)
        for p in pos:
            self.assertEqual(p["ctx"][p["answer_pos"] - 1] + "\n", p["chosen"])
            self.assertEqual(abs(p["ctx"].index(p["rejected"].strip()) - (p["answer_pos"] - 1)), 1)
        for p in [p for p in pairs if p["task"] == "D無"]:
            self.assertNotIn(p["head"], p["ctx"])
            self.assertEqual(p["chosen"], "条文からは判断できない。\n")

    def test_split_chunks(self):
        """端数を捨てて、同じ長さの片に切る。"""
        tok = lambda text, add_special_tokens: {"input_ids": list(range(len(text)))}   # noqa: E731
        self.assertEqual(split_chunks(tok, "あ" * 7, 3), [[0, 1, 2], [3, 4, 5]])


if __name__ == "__main__":
    unittest.main()
