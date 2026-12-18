"""講義・答え・共通部品のコードで、関数の中で使っているのに、どこにも定義のない名前がないかを確かめる。

コンパイルや import は通っても、関数を呼んだときに初めて NameError になる書き間違い
(例:引数に cfg を足し忘れた関数の中で cfg を使う)を、実験を回さずに見つける。

名前は次のどれかで定義されていればよい:
    関数の引数・関数の中の代入や import、外側の関数(入れ子の関数のとき)、モジュールの一番上、組み込み
ほかの関数の中で定義された名前は数えない(それを数えると、上の書き間違いを見逃す)。

実行方法(review_nlp_dl フォルダで):
    .venv/bin/python -m unittest discover -s dir_lesson_nlp_dl/code/tests -v
"""
from __future__ import annotations

import ast
import builtins
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
TARGETS = ["lecture/*.py", "answers/*.py", "common/*.py", "common/cfg/*.py"]   # 確かめるファイル
BUILTINS = set(dir(builtins))
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def bound_names(node: ast.AST) -> set[str]:
    """node の中で定義される名前(代入・引数・関数やクラスの名前・import・except の名前・global)を集める。"""
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            out |= set(n.names)
    return out


def module_names(tree: ast.Module) -> set[str]:
    """モジュールの一番上で定義される名前(関数・クラスの中身は見ない)。"""
    out: set[str] = set()
    for s in tree.body:
        out |= {s.name} if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else bound_names(s)
    return out


def undefined_in_file(path: Path) -> list[str]:
    """1つのファイルで、定義のない名前を使っている関数を「ファイル:行 関数名: [名前]」の形で返す。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    known_top = module_names(tree) | BUILTINS
    problems: list[str] = []

    def visit(node: ast.AST, outer: set[str]) -> None:
        """関数を見つけたら、外側までに定義された名前と合わせて確かめ、中の関数も同じように見る。"""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, FUNCS):
                known = outer | bound_names(child)
                used = {n.id for n in ast.walk(child) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                missing = sorted(used - known)
                if missing:
                    name = getattr(child, "name", "lambda")
                    problems.append(f"{path.relative_to(CODE_DIR)}:{child.lineno} {name}: {missing}")
                visit(child, known)
            else:
                visit(child, outer)

    visit(tree, known_top)
    return problems


class TestScope(unittest.TestCase):
    """関数の中の名前の確認。"""

    def test_no_undefined_names(self) -> None:
        files = sorted(p for pattern in TARGETS for p in CODE_DIR.glob(pattern))
        self.assertTrue(files, "確かめるファイルが見つかりません")
        problems = [p for f in files for p in undefined_in_file(f)]
        self.assertEqual(problems, [], "定義のない名前を使っている関数があります:\n" + "\n".join(problems))

    def test_detects_missing_cfg(self) -> None:
        """引数に cfg を足し忘れた関数を見つけられること(このチェック自体の確認)。"""
        import tempfile
        src = "def ok(cfg):\n    return cfg.a\n\ndef ng():\n    return cfg.a\n\ndef main():\n    cfg = 1\n    return ng()\n"
        with tempfile.TemporaryDirectory(dir=CODE_DIR) as d:
            f = Path(d) / "sample.py"
            f.write_text(src, encoding="utf-8")
            problems = undefined_in_file(f)
        self.assertEqual(len(problems), 1)
        self.assertIn("ng: ['cfg']", problems[0])


if __name__ == "__main__":
    unittest.main()
