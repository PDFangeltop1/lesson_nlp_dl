"""補講11b の符号検定のテスト。"""
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "lecture")]
from lesson11b_compare import sign_test  # noqa: E402


class SignTest(unittest.TestCase):
    """増えた数・減った数と p 値を、手計算の値と比べる。"""

    def test_counts_and_p(self) -> None:
        """増 5・減 0 なら p = 2/2^5 = 0.0625。両方正解・両方不正解の問題は数えない。"""
        self.assertEqual(sign_test([False] * 5 + [True, False], [True] * 5 + [True, False]), "増 5・減 0(p=0.062)")

    def test_no_difference(self) -> None:
        """増減が同じ数、または差がないとき、p は 1 を超えない。"""
        self.assertEqual(sign_test([True, False], [False, True]), "増 1・減 1(p=1)")
        self.assertEqual(sign_test([True], [True]), "増 0・減 0(p=1)")


if __name__ == "__main__":
    unittest.main()
