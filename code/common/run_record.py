"""保存した学習済みモデル・結果の設定が、今の YAML と同じかを確かめる部品。
初出:補講10b lesson10b_open_lm_sft.py(2026-12-24 に common へ移した。flatten は common/config.py のものを使う)。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from common.config import ConfigError, flatten

log = logging.getLogger(__name__)


def train_config(cfg, keys: list[str]) -> dict:
    """学習の結果に関わる項目(keys)だけの設定(学習済みのモデルのフォルダに記録し、使い回すときに比べる)。"""
    d = cfg.to_dict()
    return {k: d[k] for k in keys}


def config_diff(now: dict, rec: dict) -> list[str]:
    """記録した設定 rec のうち、今の設定 now と値が違う項目の名前(どちらも flatten 済み)。
    Instruct 版のプロンプトの選び方(sft.instruct_*)は、設定ごとに違ってよい(データは変わらない)ので比べない。"""
    return [k for k in rec if now.get(k, "(なし)") != rec[k] and not k.startswith("sft.instruct_")]


def saved_train_info(cfg, save_dir: Path, keys: list[str]) -> dict:
    """学習済みのモデルのフォルダの train_info.json(run_one が学習のときに書く)から、学習の記録を読む。
    記録した設定(keys の項目)が今の YAML と違うときは、別のモデルを読んでしまうのを防ぐため止める。
    (YAML 化の前に学習した Qwen の 3 つのモデルの train_info.json は、2026-12-23 に古い記録から作った)"""
    path = save_dir / cfg.paths.train_info
    if not path.exists():
        raise ConfigError(f"{save_dir} にモデルはありますが、学習の記録がありません。save_dir を新しい名前にして学習し直してください")
    saved = json.loads(path.read_text(encoding="utf-8"))
    now, rec = flatten(train_config(cfg, keys)), flatten(saved["config"])
    diff = config_diff(now, rec)
    if diff:
        raise ConfigError(f"{save_dir} のモデルは、今の YAML と違う設定で学習したものです(違う項目: {diff})。"
                          "save_dir を新しい名前にしてください")
    new = [k for k in now if k not in rec]
    if new:                                       # 記録したあとで YAML に足した項目は、比べずにログに出す
        log.info(f"学習の記録にない項目(比べていません): {new}")
    log.info(f"学習の記録を読みました: {path}")
    return saved["train"]


def check_same_data(saved: list, cfg, keys: list[str]) -> None:
    """保存した各結果の、データの作り方(keys の項目。補講10b では data・sft・aozora・eval)が、渡した YAML と同じかを確かめる。
    保存した設定にない項目(あとで YAML に足した項目)は比べない。違えば、表がずれるので止める。"""
    now = flatten({k: cfg.to_dict()[k] for k in keys})
    for s in saved:
        rec = flatten({k: s["config"][k] for k in keys})
        diff = config_diff(now, rec)
        if diff:
            raise ConfigError(f"{s['name']} の結果は、渡した YAML と違うデータの作り方です(違う項目: {diff})")
