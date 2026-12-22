"""make_optimizer:optim_impl を書かなければ今までどおり、fused なら fused の AdamW になるかを確かめる。

実行(review_nlp_dl から):
    .venv/bin/python -m unittest discover -s dir_lesson_nlp_dl/code/tests -v
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg.open_lm import make_optimizer  # noqa: E402


def _cfg(train: dict):
    """to_dict() だけを持つ、cfg.train の代わりを作る。"""
    return SimpleNamespace(train=SimpleNamespace(to_dict=lambda: train))


class TestMakeOptimizer(unittest.TestCase):
    def test_default_when_not_written(self) -> None:
        """optim_impl を書いていなければ、fused を使わない(今までの結果を再現できる)。"""
        opt = make_optimizer([torch.nn.Parameter(torch.zeros(2))], 1e-3, _cfg({}))
        self.assertFalse(opt.defaults.get("fused"))
        self.assertEqual(opt.defaults["weight_decay"], 0.0)

    def test_fused_when_written(self) -> None:
        """optim_impl: fused なら fused=True の AdamW になる。"""
        opt = make_optimizer([torch.nn.Parameter(torch.zeros(2))], 1e-3, _cfg({"optim_impl": "fused"}))
        self.assertTrue(opt.defaults["fused"])


if __name__ == "__main__":
    unittest.main()
