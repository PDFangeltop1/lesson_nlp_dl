"""common/cfg/open_lm.py のモデルによる違いを吸収する関数と、legal_sft.task_kind のテスト(数十秒)。

Qwen2.5 と llm-jp-3 のトークナイザ(Hugging Face のキャッシュにあるもの)を使う。キャッシュになければ飛ばす。
実行方法(review_nlp_dl フォルダで):
    .venv/bin/python -m unittest discover -s dir_lesson_nlp_dl/code/tests -v
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.cfg.open_lm import adds_bos, chat_prompt, d_context_chars, encode, ensure_pad, tokenize_batch  # noqa: E402
from common.cfg.legal_sft import IGNORE, task_kind  # noqa: E402


def load_tok(name: str):
    """キャッシュにあるトークナイザだけを読む(なければ None)。"""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        return None


class TestOpenLM(unittest.TestCase):
    """Qwen と llm-jp で、BOS・まとめてのトークン化・チャットテンプレートの扱いが正しいかを確かめる。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.toks = {n: load_tok(n) for n in ["Qwen/Qwen2.5-0.5B", "llm-jp/llm-jp-3-440m",
                                             "Qwen/Qwen2.5-0.5B-Instruct", "llm-jp/llm-jp-3-440m-instruct2"]}

    def tok(self, name: str):
        """トークナイザを返す。キャッシュになければこのテストを飛ばす。"""
        t = self.toks[name]
        if t is None:
            self.skipTest(f"{name} がキャッシュにない")
        return t

    def test_adds_bos(self) -> None:
        """Qwen は BOS をつけず、llm-jp はつける。"""
        self.assertFalse(adds_bos(self.tok("Qwen/Qwen2.5-0.5B")))
        self.assertTrue(adds_bos(self.tok("llm-jp/llm-jp-3-440m")))

    def test_encode_ignore_d_context(self) -> None:
        """課題D の文脈だけ損失から外すと、入力は変わらず、損失がかかるのは質問と回答だけになる(補講10c の 2b)。"""
        p = "条文 第一条 私権は、公共の福祉に適合しなければならない。\n第二条 この法律は、解釈する。\n質問 「この法律は」で始まる条文は何条か。回答 "
        self.assertEqual(d_context_chars("質問 第一条の条文は。回答 ", "質問 "), 0)   # 課題D でなければ 0
        for n in ["Qwen/Qwen2.5-0.5B", "llm-jp/llm-jp-3-440m"]:
            tok = self.tok(n)
            x0, _ = encode(tok, p, "第二条\n", False)
            x, y = encode(tok, p, "第二条\n", False, d_context_chars(p, "質問 "))
            self.assertEqual(x, x0)
            shown = tok.decode([t for t in y if t != IGNORE])
            self.assertNotIn("私権", shown)
            self.assertIn("質問", shown)
            self.assertTrue(shown.rstrip().endswith("第二条"))

    def test_encode_no_bos_inside(self) -> None:
        """プロンプトと回答をつないでも、回答の前に BOS が入らない(正解ラベルを戻すと回答に一致する)。"""
        for n in ["Qwen/Qwen2.5-0.5B", "llm-jp/llm-jp-3-440m"]:
            tok = self.tok(n)
            x, y = encode(tok, "質問 第一条の条文は。回答 ", "私権は、公共の福祉に適合しなければならない。\n", True)
            self.assertEqual(tok.decode([t for t in y if t != IGNORE]), "私権は、公共の福祉に適合しなければならない。\n", n)
            if tok.bos_token_id is not None:
                self.assertLessEqual(x.count(tok.bos_token_id), 1, n)

    def test_tokenize_batch_no_token_type_ids(self) -> None:
        """まとめてトークン化した結果に token_type_ids が入らない(llm-jp の generate がエラーになるため)。"""
        for n in ["Qwen/Qwen2.5-0.5B", "llm-jp/llm-jp-3-440m"]:
            enc = tokenize_batch(self.tok(n), ["日本の首都は", "雨の日には、"])
            self.assertEqual(set(enc.keys()), {"input_ids", "attention_mask"}, n)

    def test_chat_prompt_keeps_instruction(self) -> None:
        """どちらのテンプレートでも、指示の文がプロンプトに残り、BOS が2つにならない。"""
        system, user = "回答だけを1行で書いてください。", "質問 第一条の条文は。"
        for n in ["Qwen/Qwen2.5-0.5B-Instruct", "llm-jp/llm-jp-3-440m-instruct2"]:
            tok = self.tok(n)
            text = chat_prompt(tok, system, user)
            self.assertIn(system, text, n)
            self.assertIn(user, text, n)
            if tok.bos_token_id is not None:
                self.assertLessEqual(tok(text)["input_ids"].count(tok.bos_token_id), 1, n)

    def test_ensure_pad(self) -> None:
        """詰め物のトークンがなければ EOS を使い、あればそのまま。"""
        tok = SimpleNamespace(pad_token=None, eos_token="</s>")
        ensure_pad(tok)
        self.assertEqual(tok.pad_token, "</s>")
        tok = SimpleNamespace(pad_token="<pad>", eos_token="</s>")
        ensure_pad(tok)
        self.assertEqual(tok.pad_token, "<pad>")

    def test_chat_prompt_without_system_role(self) -> None:
        """システムの役割でエラーを出すテンプレート(Gemma など)でも、指示を質問の前に書いて返す。"""
        import copy
        tok = copy.deepcopy(self.tok("Qwen/Qwen2.5-0.5B-Instruct"))
        tok.chat_template = ("{% for m in messages %}{% if m['role'] == 'system' %}{{ raise_exception('no system') }}{% endif %}"
                             "<u>{{ m['content'] }}</u>{% endfor %}{% if add_generation_prompt %}<a>{% endif %}")
        self.assertEqual(chat_prompt(tok, "指示。", "質問。"), "<u>指示。\n質問。</u><a>")

    def test_task_kind(self) -> None:
        """学習の例から、課題 A / B / C / D有 / D無 を正しく見分ける。"""
        cfg = SimpleNamespace(sft=SimpleNamespace(refusal="該当する条文はありません。", eos="\n"))
        self.assertEqual(task_kind("質問 第一条の条文は。回答 ", "私権は…\n", cfg), "A")
        self.assertEqual(task_kind("質問 「私権は」で始まる条文は何条か。回答 ", "第一条\n", cfg), "B")
        self.assertEqual(task_kind("質問 第千百条の条文は。回答 ", "該当する条文はありません。\n", cfg), "C")
        self.assertEqual(task_kind("条文 第一条 …\n質問 …何条か。回答 ", "第一条\n", cfg), "D有")
        self.assertEqual(task_kind("条文 第二条 …\n質問 …何条か。回答 ", "条文からは判断できない。\n", cfg), "D無")


if __name__ == "__main__":
    unittest.main()
