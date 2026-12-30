"""補講11b の長い条文の評価(lesson11b_long_articles.py)の問題の作り方のテスト。モデルは使わない。"""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import load_config  # noqa: E402
from common.paths import path_of  # noqa: E402
from lecture.lesson11b_long_articles import check_items, long_items, merge_source, overlay  # noqa: E402


class TestLesson11bLong(unittest.TestCase):
    def test_items(self):
        """2 つのモデルで同じ問題になり、学習に使った条文と重ならず、答えの位置がほぼ均等になる。"""
        built = []
        for m in ("llmjp", "sarashina"):
            c = load_config(path_of(f"configs/lesson11b/{m}/long/0_start.yaml"))[0]
            cfg = overlay(merge_source(load_config(path_of(c.dpo_config))[0]), c)
            built.append(long_items(cfg))
            check_items(built[-1], cfg)
        self.assertEqual(built[0], built[1])
        pos = Counter(p["answer_pos"] for p in built[0] if p["task"] == "D有")
        self.assertEqual(sorted(pos), [1, 2, 3, 4, 5])
        self.assertLessEqual(max(pos.values()) - min(pos.values()), 1)


if __name__ == "__main__":
    unittest.main()
