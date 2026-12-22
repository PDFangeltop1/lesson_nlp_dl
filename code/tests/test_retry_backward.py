"""lesson10b_open_lm_sft.retry_backward(勾配が大きいときの計算し直しと、飛ばすかどうかの判断)のテスト(数秒)。

実行方法(review_nlp_dl フォルダで):
    .venv/bin/python -m unittest discover -s dir_lesson_nlp_dl/code/tests -v
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/ を足す(common を読むため)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))   # lesson10b_open_lm_sft を読むため
from lesson10b_open_lm_sft import retry_backward  # noqa: E402

CFG = SimpleNamespace(train=SimpleNamespace(max_retry=5, gnorm_limit=1000.0, grad_clip=1.0))


def fake(norms: list[float]):
    """呼ぶたびに、勾配のノルムが norms の順になるように勾配を入れる compute と、その重みを返す。"""
    w = torch.nn.Parameter(torch.zeros(1))
    calls = []

    def compute():
        """勾配を入れて、損失として呼んだ回数を返す。"""
        w.grad = torch.tensor([norms[len(calls)]])
        calls.append(1)
        return float(len(calls))
    return compute, [w], calls


class TestRetryBackward(unittest.TestCase):
    """計算し直しの回数と、使ってよい勾配かどうかの判断を確かめる。"""

    def test_ok_first(self) -> None:
        """最初から正常なら、計算し直さない。勾配はクリップされる。"""
        compute, params, calls = fake([5.0])
        loss, gnorm, retries, ok = retry_backward(compute, params, CFG)
        self.assertEqual((gnorm, retries, ok, len(calls)), (5.0, 0, True, 1))
        self.assertAlmostEqual(params[0].grad.item(), 1.0, places=5)

    def test_ok_after_retry(self) -> None:
        """2 回異常のあとで正常なら、計算し直し 2 回で使ってよい勾配になる。"""
        compute, params, calls = fake([5e4, float("nan"), 3.0])
        _, gnorm, retries, ok = retry_backward(compute, params, CFG)
        self.assertEqual((gnorm, retries, ok, len(calls)), (3.0, 2, True, 3))

    def test_give_up(self) -> None:
        """計算し直しを max_retry 回しても異常なら、使ってはいけない勾配として返す(全部で max_retry + 1 回計算)。"""
        compute, params, calls = fake([5e4] * 6)
        _, gnorm, retries, ok = retry_backward(compute, params, CFG)
        self.assertEqual((gnorm, retries, ok, len(calls)), (5e4, 5, False, 6))


if __name__ == "__main__":
    unittest.main()
