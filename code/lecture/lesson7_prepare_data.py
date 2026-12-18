"""第7回:ミニGPT用のデータ準備(民法の条文を e-Gov 法令API から取得してテキストにする)

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson7_prepare_data.py
    (設定は configs/lesson7/prepare_data/egov_minpo.yaml。別の YAML を使うときは --config <YAML>)

出力(YAML の paths に書いた場所。今は dir_lesson_nlp_dl/data/。Git には含めない):
    minpo.xml        取得した XML そのもの
    minpo.txt        本則の条文を「第N条 本文」の1行ずつにしたテキスト
    minpo_meta.json  取得日時・法令番号・条の数など(法改正に備えて記録する)

学習はしないので check_phase() と visualize() だけを呼ぶ。
"""
from __future__ import annotations

import json
import logging
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import load_config, parse_args  # noqa: E402
from common.paths import CONFIGS_DIR, path_of  # noqa: E402

# ==================== 設定 ====================
# 法令ID・API・保存先・表示の数は YAML に書く(--config がなければ DEFAULT_CONFIG を読む)
DEFAULT_CONFIG = CONFIGS_DIR / "lesson7" / "prepare_data" / "egov_minpo.yaml"

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


def fetch_xml(cfg) -> bytes:
    """e-Gov 法令API から民法の XML を取得する(保存済みならそれを使う)。"""
    xml_path, url = path_of(cfg.paths.law_xml), api_url(cfg)
    if xml_path.exists():
        log.info("保存済みの XML を使います: %s", xml_path)
        return xml_path.read_bytes()
    log.info("取得開始: %s", url)
    try:
        with urllib.request.urlopen(url, timeout=cfg.api.timeout_sec) as r:
            data = r.read()
    except Exception as e:  # ネットワークエラーなど
        log.error("取得に失敗しました: %s", e)
        raise
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path.write_bytes(data)
    log.info("取得終了: %d バイト", len(data))
    return data


def article_text(article: ET.Element) -> str:
    """1つの条(Article)から、見出しと本文の文(Sentence)をつないだ1行を作る。"""
    title = article.findtext("ArticleTitle", default="")
    sentences = ["".join(s.itertext()) for s in article.iter("Sentence")]
    return title + " " + "".join(sentences)


def api_url(cfg) -> str:
    """e-Gov 法令API の URL(YAML の api.url_base に法令ID をつなぐ)。"""
    return cfg.api.url_base + cfg.api.law_id


def parse(xml_bytes: bytes, cfg) -> tuple[list[str], dict]:
    """XML から本則の条文を取り出し、条文のリストとメタ情報を返す。"""
    root = ET.fromstring(xml_bytes)
    body = root.find(".//LawBody")
    main = body.find("MainProvision")  # 本則だけを使う(附則は除く)
    lines = [article_text(a) for a in main.iter("Article")]
    lines = [l for l in lines if "削除" != l.split(" ", 1)[-1]]  # 本文が「削除」だけの条は除く
    meta = {
        "law_id": cfg.api.law_id,
        "law_num": root.findtext(".//Law/LawNum", default=""),
        "law_title": body.findtext("LawTitle", default=""),
        "fetched_at": datetime.fromtimestamp(path_of(cfg.paths.law_xml).stat().st_mtime, timezone.utc).isoformat(),
        "num_articles": len(lines),
        "num_chars": sum(len(l) + 1 for l in lines),
        "source": api_url(cfg),
    }
    return lines, meta


def check_phase(cfg) -> tuple[list[str], dict]:
    """取得・分割・保存を行い、結果を返す。"""
    lines, meta = parse(fetch_xml(cfg), cfg)
    txt, meta_path = path_of(cfg.paths.law_txt), path_of(cfg.paths.law_meta)
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("保存しました: %s, %s", txt, meta_path)
    return lines, meta


def visualize(lines: list[str], meta: dict, cfg) -> None:
    """メタ情報と、条文の例、文字の種類数を表示する。"""
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    for l in lines[:cfg.show.n]:
        print(" ", l)
    text = "\n".join(lines)
    print(f"文字の種類(語彙数): {len(set(text))}")


def main() -> None:
    """データ準備を実行する。"""
    path, _, _ = parse_args(sys.argv[1:])
    cfg = load_config(path or DEFAULT_CONFIG)[0]
    lines, meta = check_phase(cfg)
    visualize(lines, meta, cfg)


if __name__ == "__main__":
    main()
