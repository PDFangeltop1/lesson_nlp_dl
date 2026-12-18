"""講義のコードが共通で使うフォルダの場所と、YAML に書いたパスを絶対パスにする関数。

入力・出力のパス(データ、モデル、結果の保存先、民法のテキストなど)は、すべて各実験の YAML の paths に書く
(講義のフォルダ dir_lesson_nlp_dl からの相対パス)。ここに残すのは、YAML を探すための出発点だけ。

部品と初出の回:
    ROOT_DIR, CONFIGS_DIR, path_of   切り出しのとき(第7回〜補講10b のパスを YAML に移したときに整理)
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
"""講義のフォルダ dir_lesson_nlp_dl。YAML に書いたパスの基準。"""

CONFIGS_DIR = ROOT_DIR / "configs"
"""実験の設定の YAML。YAML を探すための出発点なので、ここだけはコードに書く。"""


def path_of(rel: str) -> Path:
    """YAML に書いた、講義のフォルダからの相対パスを絶対パスにする。"""
    return ROOT_DIR / rel
