"""実験の設定を読み込む。1 つの実験に 1 つの YAML を作り、全部の項目と値をそこに書く。

置き方:
    configs/lessonN/<実験の名前>.yaml   その実験の全部の項目と値(コードには設定を宣言しない)

使い方(各回のコード):
    cfg, run_dir = setup()          # --config <YAML> と --overwrite をコマンドラインから読む。保存先は YAML の paths.results_dir
    cfg.train.lr                                          # ドットで使う。値は変えられない

決まり:
- 一度回した YAML は書き換えない(最優先)。結果のフォルダに写した YAML と 1 文字でも違えば、
  --overwrite を付けていても止める。条件を変えるときは、新しい名前で別の YAML を作る。
  ただし、コードの整理(refactor)のために YAML を書き換えるのはよい(ALLOW_REWRITE = True。2026-12-18 ユーザー決定)。
  そのときは --overwrite を付ければ書き換えた YAML も回せる(警告を出す)。この決まりの目的は、実験の記録を正確に残すこと。
- 結果の保存先は、setup に渡すか、YAML の paths.results_dir(講義のフォルダからの相対パス)に書く。
- 中身が同じ YAML で回し直すときは、--overwrite が必要。
- 同じフォルダのほかの YAML と比べて、次の場合は止める:
    ほかの YAML にもある項目で、型が違う(整数と小数はどちらでもよい)
    ほかの YAML にない項目で、ほかの項目と名前が似ている(書き間違いとみなす)
  ほかの YAML にない新しい項目と、この YAML にない項目は、ログに出すだけで通す。
- 1e-5 のように文字列として読まれる数は止める(1.0e-5 と書く)。
- eval() は使わない(YAML は yaml.safe_load で読む)。
"""
from __future__ import annotations

import difflib
import logging
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import yaml

log = logging.getLogger(__name__)
SOURCE_NAME = "config_source.yaml"      # 結果のフォルダに写す、回したときの YAML
ALLOW_REWRITE = True                     # コードの整理(refactor)のための YAML の書き換えは許す(2026-12-18 ユーザー決定)。実験の条件を変えるときは新しい YAML を作る
SIMILAR_CUTOFF = 0.8                     # 項目名がこれ以上似ていたら書き間違いとみなす(difflib の類似度)
NUMBER_LIKE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")   # 数に見える文字列(1e-5 など)


class ConfigError(ValueError):
    """設定ファイルの書き方、ほかの YAML との食い違い、書き換えを見つけたときのエラー。"""


class Settings:
    """読み込んだ設定の入れ物。cfg.train.lr のようにドットで使い、値は変えられない。"""

    def __init__(self, data: dict) -> None:
        object.__setattr__(self, "_data", {k: Settings(v) if isinstance(v, dict) else _freeze(v)
                                           for k, v in data.items()})

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"設定に {name} という項目はありません。ある項目: {', '.join(self._data)}") from None

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("設定は実行中に変えられません")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Settings) and self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        return f"Settings({self.to_dict()})"

    def keys(self) -> list[str]:
        """この階層の項目名の一覧を返す。"""
        return list(self._data)

    def to_dict(self) -> dict:
        """普通の辞書に戻す(タプルはリストにする)。"""
        return {k: v.to_dict() if isinstance(v, Settings) else _thaw(v) for k, v in self._data.items()}


def _freeze(v: Any) -> Any:
    """リストをタプルにして、中身を変えられないようにする。"""
    return tuple(_freeze(x) for x in v) if isinstance(v, list) else v


def _thaw(v: Any) -> Any:
    """タプルをリストに戻す。"""
    return [_thaw(x) for x in v] if isinstance(v, tuple) else v


# ==================== 読み込みと書き方の確認 ====================
def read_yaml(path: Path) -> dict:
    """YAML を安全に読み(eval は使わない)、「項目: 値」の形であることを確かめて返す。"""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"設定ファイルがありません: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} を YAML として読めません: {e}") from None
    if not isinstance(data, dict) or not data:
        raise ConfigError(f"{path} には「項目: 値」を 1 つ以上書いてください")
    return data


def flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    """入れ子の辞書を {"train.lr": 値, ...} の形にする(リストは 1 つの値として扱う)。"""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _check_number_like(flat: dict[str, Any], path: Path) -> None:
    """数に見える文字列(1e-5 など)をエラーにする。リストの中も確かめる。"""
    for key, v in flat.items():
        for i, x in enumerate(v if isinstance(v, list) else [v]):
            if isinstance(x, str) and NUMBER_LIKE.match(x.strip()):
                where = f"{key}[{i}]" if isinstance(v, list) else key
                raise ConfigError(f"{path}: {where} の値 {x!r} は文字列として読まれました(1e-5 は 1.0e-5 と書く)")


# ==================== ほかの YAML との比較 ====================
def _kind(v: Any) -> Optional[str]:
    """型の比較に使う種類を返す。null は比べないので None。"""
    if v is None:
        return None
    if isinstance(v, bool):
        return "true / false"
    if isinstance(v, (int, float)):
        return "数"                                          # 整数と小数はどちらでもよい
    if isinstance(v, str):
        return "文字列"
    if isinstance(v, list):
        return "リスト"
    if isinstance(v, dict):
        return "項目の集まり"
    return type(v).__name__


def _sibling_kinds(path: Path) -> dict[str, set[str]]:
    """同じフォルダのほかの YAML を読み、{項目名: そこで使われている型の種類の集合} を返す。"""
    kinds: dict[str, set[str]] = {}
    for p in sorted(set(path.parent.glob("*.yaml")) | set(path.parent.glob("*.yml"))):
        if p.resolve() == path.resolve():
            continue
        try:
            flat = flatten(read_yaml(p))
        except ConfigError as e:                              # 壊れた YAML は比較に使わず、知らせるだけ
            log.warning("比較に使えない YAML を飛ばしました: %s", e)
            continue
        for k, v in flat.items():
            kinds.setdefault(k, set())
            if _kind(v) is not None:
                kinds[k].add(_kind(v))
    return kinds


def check_against_siblings(path: Path, flat: dict[str, Any]) -> dict[str, list[str]]:
    """同じフォルダのほかの YAML と項目・型を比べ、問題があれば止める。{"新しい項目": [...], "ない項目": [...]} を返す。"""
    known = _sibling_kinds(path)
    if not known:
        return {"新しい項目": [], "ない項目": []}
    new = []
    for key, v in flat.items():
        if key in known:
            k = _kind(v)
            if k is not None and known[key] and k not in known[key]:
                raise ConfigError(f"{path}: {key} は、ほかの YAML では {' / '.join(sorted(known[key]))} ですが、"
                                  f"この YAML では {v!r}({k})です")
            continue
        parents = [key.rsplit(".", n)[0] for n in range(1, key.count(".") + 1)]
        if any(p in known and "項目の集まり" not in known[p] and known[p] for p in parents):
            raise ConfigError(f"{path}: {key} の親の項目は、ほかの YAML では値(項目の集まりではない)です")
        if any(k.startswith(key + ".") for k in known):
            raise ConfigError(f"{path}: {key} は、ほかの YAML では項目の集まり(下に項目がある)です")
        close = difflib.get_close_matches(key, list(known), n=1, cutoff=SIMILAR_CUTOFF)
        if close:
            raise ConfigError(f"{path}: {key} という項目は、ほかの YAML にありません。{close[0]} の書き間違いではありませんか?")
        new.append(key)
    missing = sorted(set(known) - set(flat))
    return {"新しい項目": new, "ない項目": missing}


def load_config(path: Path) -> tuple[Settings, dict[str, list[str]]]:
    """実験の YAML を読み、書き方とほかの YAML との食い違いを確かめて、(設定, 比較の報告) を返す。"""
    path = Path(path)
    data = read_yaml(path)
    flat = flatten(data)
    _check_number_like(flat, path)
    report = check_against_siblings(path, flat)
    return Settings(data), report


# ==================== 表示と保存 ====================
def format_config(cfg: Settings, report: Optional[dict[str, list[str]]] = None) -> str:
    """設定を 1 行 1 項目の文字列にする。ほかの YAML にない新しい項目には (新しい項目) を付ける。"""
    new = set((report or {}).get("新しい項目", []))
    lines = [f"{k}{' (新しい項目)' if k in new else ''}: {v}" for k, v in flatten(cfg.to_dict()).items()]
    missing = (report or {}).get("ない項目", [])
    if missing:
        lines.append(f"(ほかの YAML にあって、この YAML にない項目: {', '.join(missing)})")
    return "\n".join(lines)


def prepare_run(path: Path, results_dir: Path, overwrite: bool) -> Path:
    """結果の保存先 results_dir/<YAML の名前>/ を用意して YAML を写し、その場所を返す。書き換えた YAML なら止める。"""
    path = Path(path)
    run_dir = Path(results_dir) / path.stem
    source = run_dir / SOURCE_NAME
    if source.exists() and source.read_bytes() != path.read_bytes():
        if ALLOW_REWRITE and overwrite:
            log.warning("%s は前に回したときから書き換えられています(コードの整理のための書き換えとして、--overwrite で回し直します)", path)
        else:
            raise ConfigError(f"{path} は、前に回したとき({source})から書き換えられています。"
                              "一度回した YAML は書き換えないでください。元に戻すか、新しい名前で別の YAML を作ってください")
    if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
        raise ConfigError(f"{run_dir} にはすでに結果があります。同じ YAML で回し直すときは --overwrite を付けてください")
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, source)
    log.info("結果の保存先: %s", run_dir)

    log.info("path: %s", path)
    log.info("source: %s", source)

    return run_dir


# ==================== コマンドライン ====================
def parse_args(argv: list[str]) -> tuple[Optional[Path], bool, list[str]]:
    """argv から --config <パス> と --overwrite を取り出し、(パス, 上書きするか, 残りの引数)を返す。"""
    rest, path, overwrite, i = [], None, False, 0
    while i < len(argv):
        if argv[i] == "--config":
            if i + 1 >= len(argv):
                raise ConfigError("--config のあとに設定ファイルのパスを書いてください")
            path, i = Path(argv[i + 1]), i + 2
        elif argv[i] == "--overwrite":
            overwrite, i = True, i + 1
        else:
            rest.append(argv[i])
            i += 1
    return path, overwrite, rest


def setup(results_dir: Optional[Path] = None, argv: Optional[list[str]] = None) -> tuple[Settings, Path]:
    """--config の YAML を読み、確かめてログに出し、結果の保存先を用意して (設定, 保存先) を返す。"""
    path, overwrite, _ = parse_args(sys.argv[1:] if argv is None else argv)
    if path is None:
        raise ConfigError("--config で実験の YAML を指定してください(例: --config configs/lesson13/rank16.yaml)")
    cfg, report = load_config(path)
    log.info("設定: %s\n%s", path, format_config(cfg, report))
    if results_dir is None:                 # 保存先を YAML の paths.results_dir から決める
        from common.paths import path_of
        results_dir = path_of(cfg.paths.results_dir)
    return cfg, prepare_run(path, results_dir, overwrite)


def results_dir_of(config_dir: Path) -> Path:
    """まとめのモード用:YAML のフォルダの最初の YAML から、結果の保存先(paths.results_dir)を読む。"""
    from common.paths import path_of
    yamls = sorted(Path(config_dir).glob("*.yaml"))
    if not yamls:
        raise ConfigError(f"{config_dir} に YAML がありません")
    return path_of(read_yaml(yamls[0])["paths"]["results_dir"])
