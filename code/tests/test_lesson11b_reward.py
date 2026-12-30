"""補講11b の報酬モデルと Best-of-N(lesson11b_reward_bon.py)の部品のテスト。小さい Llama を CPU で動かす。"""
import math
import sys
import unittest
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import Settings  # noqa: E402
from lecture.lesson11b_reward_bon import all_rewards, bon_result, pick, rewards, to_reward_model, train_reward  # noqa: E402

CFG = Settings({"seed": 0, "log": {"interval": 100}, "eval": {"logprob_batch": 3}, "reward": {"head_lr_mult": 10},
                "train": {"train_steps": 40, "batch_size": 2, "micro_batch": 1, "max_lr": 1e-3, "min_lr": 1e-4, "warmup_steps": 1, "pad_multiple": 8,
                          "no_train_mask": True, "grad_clip": 1.0, "gnorm_limit": 1e9, "max_retry": 0, "empty_cache_every": 100}})


class TestLesson11bReward(unittest.TestCase):
    def test_train(self):
        """最初の損失は ln 2、学習で chosen の報酬が rejected より高くなり、まとめても 1 例ずつでも報酬は同じ。"""
        torch.manual_seed(0)
        rm = to_reward_model(LlamaForCausalLM(LlamaConfig(vocab_size=20, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                                          num_attention_heads=2, attn_implementation="eager")))
        enc = [(([1, 2, 3, 5], [0] * 4), ([1, 2, 6, 5], [0] * 4)), (([1, 8, 9, 2, 3, 5], [0] * 6), ([1, 8, 9, 2, 7, 5], [0] * 6))]
        info = train_reward(rm, enc, 0, CFG)
        self.assertAlmostEqual(info["hist"][0]["loss"], math.log(2), places=5)
        rows = [r for pair in enc for r in pair]
        r = all_rewards(rm, rows, 0, CFG)
        self.assertTrue(r[0] > r[1] and r[2] > r[3])
        for i, row in enumerate(rows):
            self.assertAlmostEqual(r[i].item(), rewards(rm, [row], 0, CFG).item(), places=4)

    def test_pick(self):
        """選び方ごとの回答と、正解率の数え方。"""
        c, r = ["第一条", "第二条", "第二条", "第三条"], [0.1, 0.2, 0.2, 0.9]
        self.assertEqual(pick(c, r), {"サンプル1個": "第一条", "多数決": "第二条", "報酬が最大": "第三条"})
        items = [{"task": "D有", "head": "第三条"}, {"task": "D無", "head": "第一条"}]
        res = bon_result(items, ["第二条", "条文からは判断できない。"], [c, c], [r, r], CFG)
        self.assertEqual((res["D有"]["報酬が最大"], res["D有"]["多数決"], res["D有"]["どれかが正解"]), (1.0, 0.0, 1.0))
        self.assertEqual((res["D無"]["greedy"], res["D無"]["どれかが正解"]), (1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
