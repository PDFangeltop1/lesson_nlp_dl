"""実験の結果を保存し、いくつかの実験の結果をまとめて読む部品(1 回 1 設定で回し、あとで表にまとめるため)。

部品と初出の回(すべて 第7回 lesson7_mini_gpt.py、YAML に移したときに作った):
    save_result    1 つの実験の結果を、結果のフォルダ(run_dir)の result.json に保存する
    load_results   結果のフォルダの下にある、全部の実験の result.json を読む
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)
RESULT_NAME = "result.json"     # 1 つの実験の結果を保存するファイルの名前


def save_result(run_dir: Path, result: dict) -> Path:
    """結果を run_dir/result.json に保存して、そのパスを返す。
    初出:第7回 lesson7_mini_gpt.py"""
    path = Path(run_dir) / RESULT_NAME
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("結果を保存しました: %s", path)
    return path


def load_results(results_dir: Path) -> dict[str, dict]:
    """results_dir/<実験の名前>/result.json を全部読み、{実験の名前: 結果} を名前の順で返す。
    初出:第7回 lesson7_mini_gpt.py"""
    out = {}
    for path in sorted(Path(results_dir).glob(f"*/{RESULT_NAME}")):
        try:
            out[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:          # 壊れた結果は飛ばして知らせる
            log.warning("読めない結果を飛ばしました: %s(%s)", path, e)
    if not out:
        log.warning("結果がありません: %s", results_dir)
    return out
