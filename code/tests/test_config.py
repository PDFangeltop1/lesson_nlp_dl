"""common/config.py のテスト(数秒)。

実行方法(review_nlp_dl フォルダで):
    .venv/bin/python -m unittest discover -s dir_lesson_nlp_dl/code/tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
import common.config as C  # noqa: E402
from common.config import ConfigError, format_config, load_config, parse_args, prepare_run, setup  # noqa: E402

FIRST = """\
seed: 0                 # 乱数のシード
name: rank8
works: [kokoro, rashomon]
limit: null
train:
  lr: 2.0e-4
  epochs: 3
  use_mask: true
lora:
  rank: 8
  alpha: 16
"""


class TestConfig(unittest.TestCase):
    """実験の YAML の読み込み・ほかの YAML との比較・書き換えの防止を確かめる。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "lesson13"
        self.dir.mkdir()
        self.results = Path(self.tmp.name) / "results"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write(self, name: str, text: str) -> Path:
        """設定のフォルダに YAML を書く。"""
        p = self.dir / name
        p.write_text(text, encoding="utf-8")
        return p

    def second(self, change: str) -> Path:
        """1 つ目の YAML(rank8.yaml)を置いたうえで、2 つ目の YAML を書く。"""
        self.write("rank8.yaml", FIRST)
        return self.write("exp.yaml", change)

    # ---------- 読み込み ----------
    def test_first_yaml_alone(self) -> None:
        cfg, report = load_config(self.write("rank8.yaml", FIRST))
        self.assertEqual((cfg.train.lr, cfg.lora.rank, cfg.works, cfg.limit), (2.0e-4, 8, ("kokoro", "rashomon"), None))
        self.assertEqual(report, {"新しい項目": [], "ない項目": []})

    def test_same_items_pass(self) -> None:
        cfg, report = load_config(self.second(FIRST.replace("rank: 8", "rank: 16").replace("lr: 2.0e-4", "lr: 1")))
        self.assertEqual((cfg.lora.rank, cfg.train.lr), (16, 1))             # 整数と小数はどちらでもよい
        self.assertEqual(report, {"新しい項目": [], "ない項目": []})

    def test_new_and_missing_items_pass(self) -> None:
        text = FIRST.replace("  alpha: 16\n", "  dropout: 0.05\n")         # alpha をなくし、dropout を足す
        cfg, report = load_config(self.second(text))
        self.assertEqual(report, {"新しい項目": ["lora.dropout"], "ない項目": ["lora.alpha"]})
        shown = format_config(cfg, report)
        self.assertIn("lora.dropout (新しい項目): 0.05", shown)
        self.assertIn("この YAML にない項目: lora.alpha", shown)

    # ---------- 止めるもの ----------
    def test_typo_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "lora.rank の書き間違い"):
            load_config(self.second(FIRST.replace("rank: 8", "rnak: 8")))
        with self.assertRaisesRegex(ConfigError, "train.epochs の書き間違い"):
            load_config(self.second(FIRST.replace("epochs: 3", "epoch: 3")))

    def test_type_mismatch_rejected(self) -> None:
        cases = [
            ("epochs: 3", "epochs: abc", "数"),
            ("use_mask: true", "use_mask: 1", "true / false"),
            ("name: rank8", "name: 8", "文字列"),
            ("works: [kokoro, rashomon]", "works: kokoro", "リスト"),
        ]
        for old, new, msg in cases:
            with self.subTest(new=new):
                with self.assertRaisesRegex(ConfigError, msg):
                    load_config(self.second(FIRST.replace(old, new)))

    def test_structure_mismatch_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "項目の集まり"):
            load_config(self.second(FIRST.replace("lora:\n  rank: 8\n  alpha: 16\n", "lora: 8\n")))

    def test_null_is_not_compared(self) -> None:
        cfg, _ = load_config(self.second(FIRST.replace("limit: null", "limit: 100")))
        self.assertEqual(cfg.limit, 100)

    def test_number_like_strings_rejected(self) -> None:
        for old, new in [("lr: 2.0e-4", "lr: 1e-5"), ("epochs: 3", 'epochs: "8"'),
                         ("works: [kokoro, rashomon]", "works: [kokoro, 1e-3]")]:
            with self.subTest(new=new):
                with self.assertRaisesRegex(ConfigError, "1.0e-5 と書く"):
                    load_config(self.write("rank8.yaml", FIRST.replace(old, new)))

    def test_bad_files_rejected(self) -> None:
        with self.assertRaisesRegex(ConfigError, "ありません"):
            load_config(self.dir / "none.yaml")
        with self.assertRaisesRegex(ConfigError, "1 つ以上"):
            load_config(self.write("empty.yaml", ""))
        with self.assertRaisesRegex(ConfigError, "YAML として読めません"):
            load_config(self.write("broken.yaml", "train: [1, 2\n"))

    def test_broken_sibling_is_skipped(self) -> None:
        self.write("broken.yml", "train: [1, 2\n")
        cfg, _ = load_config(self.second(FIRST))
        self.assertEqual(cfg.lora.rank, 8)

    def test_read_only(self) -> None:
        cfg, _ = load_config(self.write("rank8.yaml", FIRST))
        with self.assertRaises(AttributeError):
            cfg.train.lr = 1.0
        with self.assertRaisesRegex(AttributeError, "ある項目"):
            cfg.train.momentum
        with self.assertRaises(AttributeError):
            cfg.works.append("x")                                            # リストはタプルになっている

    # ---------- 書き換えの防止(最優先) ----------
    def test_rewritten_yaml_is_always_rejected(self) -> None:
        C.ALLOW_REWRITE = False   # 整理の時期の例外を外して確かめる
        self.addCleanup(setattr, C, "ALLOW_REWRITE", True)
        path = self.write("rank8.yaml", FIRST)
        run = prepare_run(path, self.results, overwrite=False)
        self.assertEqual((run / "config_source.yaml").read_text(encoding="utf-8"), FIRST)
        self.write("rank8.yaml", FIRST.replace("rank: 8", "rank: 9"))       # 回したあとで書き換える
        for ow in (False, True):
            with self.subTest(overwrite=ow):
                with self.assertRaisesRegex(ConfigError, "書き換えられています"):
                    prepare_run(path, self.results, overwrite=ow)
        self.write("rank8.yaml", FIRST.replace("# 乱数のシード", "# シード"))  # コメントだけでも書き換え
        with self.assertRaisesRegex(ConfigError, "書き換えられています"):
            prepare_run(path, self.results, overwrite=True)

    def test_same_yaml_needs_overwrite(self) -> None:
        path = self.write("rank8.yaml", FIRST)
        prepare_run(path, self.results, overwrite=False)
        with self.assertRaisesRegex(ConfigError, "--overwrite"):
            prepare_run(path, self.results, overwrite=False)
        self.assertEqual(prepare_run(path, self.results, overwrite=True).name, "rank8")

    # ---------- コマンドライン ----------
    def test_parse_args(self) -> None:
        p, ow, rest = parse_args(["one", "--config", "x.yaml", "--overwrite", "マスクあり"])
        self.assertEqual((p, ow, rest), (Path("x.yaml"), True, ["one", "マスクあり"]))
        self.assertEqual(parse_args([]), (None, False, []))
        with self.assertRaises(ConfigError):
            parse_args(["--config"])

    def test_setup(self) -> None:
        with self.assertRaisesRegex(ConfigError, "--config で"):
            setup(self.results, argv=[])
        path = self.write("rank8.yaml", FIRST)
        cfg, run = setup(self.results, argv=["--config", str(path)])
        self.assertEqual((cfg.lora.rank, run.name), (8, "rank8"))


if __name__ == "__main__":
    unittest.main()
