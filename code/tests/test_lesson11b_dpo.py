"""補講11b の DPO(lesson11b_open_lm_dpo.py)の部品のテスト。小さい Llama を CPU で動かす(ダウンロードはしない)。"""
import math
import sys
import unittest
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg.legal_sft import IGNORE  # noqa: E402
from common.cfg.open_lm import token_loss, pad_batch  # noqa: E402
from common.config import Settings, load_config  # noqa: E402
from common.paths import CONFIGS_DIR  # noqa: E402
from lecture.lesson11b_open_lm_dpo import merge_source, seq_logprob, train_phase  # noqa: E402

TRAIN = {"train_steps": 30, "batch_size": 2, "micro_batch": 1, "max_lr": 1e-3, "min_lr": 1e-4, "warmup_steps": 1, "pad_multiple": 8,
         "no_train_mask": True, "grad_clip": 1.0, "gnorm_limit": 1e9, "max_retry": 0, "sft_weight": 1.0, "empty_cache_every": 100}


def cfg_of(method: str) -> Settings:
    """テスト用の設定。"""
    return Settings({"name": "t", "method": method, "beta": 0.5, "seed": 0, "train": TRAIN, "log": {"interval": 100}})


def row(prompt: list, ans: list) -> tuple:
    """(入力, 正解ラベル) を作る。"""
    return prompt + ans, [IGNORE] * len(prompt) + ans


class Tok:
    pad_token_id = 0


class TestLesson11bDpo(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = LlamaForCausalLM(LlamaConfig(vocab_size=20, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                                  num_attention_heads=2, attn_implementation="eager")).eval()
        self.enc = [(row([1, 2], [3, 4, 5]), row([1, 2], [6, 7])), (row([1, 8, 9, 2], [10, 5]), row([1, 8, 9, 2], [11, 12, 5]))]

    def ref(self, cfg):
        """今のモデルの log π(chosen, rejected)。"""
        with torch.no_grad():
            return tuple(seq_logprob(self.model, [e[s] for e in self.enc], 0, cfg) for s in (0, 1))

    def test_seq_logprob(self):
        """長さの違う例をまとめても 1 例ずつと同じで、合計は token_loss(平均)× トークン数と一致する。"""
        cfg = cfg_of("dpo")
        rows = [e[0] for e in self.enc]
        lp = seq_logprob(self.model, rows, 0, cfg)
        for i, r in enumerate(rows):
            n = sum(t != IGNORE for t in r[1])
            self.assertAlmostEqual(lp[i].item(), -n * token_loss(self.model, *pad_batch([r], 0, cfg), cfg).item(), places=3)

    def test_train(self):
        """最初の DPO の損失は ln 2 で、DPO も SFT も学習で chosen の log π が上がる。DPO は差を広げる。"""
        for method in ("dpo", "sft", "dpo_sft"):
            self.setUp()
            cfg = cfg_of(method)
            c0, r0 = self.ref(cfg)
            info = train_phase(self.model, Tok, self.enc, (c0, r0), cfg)
            c1, r1 = self.ref(cfg)
            self.assertGreater(c1.sum().item(), c0.sum().item())
            if method == "dpo":
                self.assertAlmostEqual(info["hist"][0]["loss"], math.log(2), places=4)
            if method == "dpo_sft":                     # 最初の損失 = ln 2 + chosen のトークン平均の損失(5 トークン)
                self.assertAlmostEqual(info["hist"][0]["loss"], math.log(2) - c0.sum().item() / 5, places=4)
            if method != "sft":
                self.assertGreater(((c1 - r1) - (c0 - r0)).min().item(), 0)

    def test_yaml(self):
        """dpo フォルダの YAML は、source_config と重ねて読め、ステップ数がそろっている。"""
        cfgs = [merge_source(load_config(p)[0]) for p in sorted((CONFIGS_DIR / "lesson11b/llmjp/dpo").glob("*.yaml"))]
        self.assertEqual({c.train.train_steps for c in cfgs}, {150})
        self.assertTrue(all(c.train.grad_clip == 1.0 and c.eval.gen_batch == 16 for c in cfgs))


if __name__ == "__main__":
    unittest.main()
