"""第7回:ミニGPT用のデータ準備(民法の条文を e-Gov 法令API から取得してテキストにする)

実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/lecture/lesson7_prepare_data.py

出力(dir_lesson_nlp_dl/data/ に保存。Git には含めない):
    minpo.xml        取得した XML そのもの
    minpo.txt        本則の条文を「第N条 本文」の1行ずつにしたテキスト
    minpo_meta.json  取得日時・法令番号・条の数など(法改正に備えて記録する)

学習はしないので check_phase() と visualize() だけを呼ぶ。
"""
from __future__ import annotations

import json
import logging
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

# ==================== 設定 ====================
LAW_ID = "129AC0000000089"  # 民法の法令ID
API_URL = f"https://laws.e-gov.go.jp/api/1/lawdata/{LAW_ID}"  # e-Gov 法令API(v1)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"  # dir_lesson_nlp_dl/data
XML_PATH = DATA_DIR / "minpo.xml"
TXT_PATH = DATA_DIR / "minpo.txt"
META_PATH = DATA_DIR / "minpo_meta.json"
TIMEOUT_SEC = 60            # API の待ち時間の上限(秒)
NUM_LINES_TO_SHOW = 3       # 表示する条文の数

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


def fetch_xml() -> bytes:
    """e-Gov 法令API から民法の XML を取得する(保存済みならそれを使う)。"""
    if XML_PATH.exists():
        log.info("保存済みの XML を使います: %s", XML_PATH)
        return XML_PATH.read_bytes()
    log.info("取得開始: %s", API_URL)
    try:
        with urllib.request.urlopen(API_URL, timeout=TIMEOUT_SEC) as r:
            data = r.read()
    except Exception as e:  # ネットワークエラーなど
        log.error("取得に失敗しました: %s", e)
        raise
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    XML_PATH.write_bytes(data)
    log.info("取得終了: %d バイト", len(data))
    return data


def article_text(article: ET.Element) -> str:
    """1つの条(Article)から、見出しと本文の文(Sentence)をつないだ1行を作る。"""
    title = article.findtext("ArticleTitle", default="")
    sentences = ["".join(s.itertext()) for s in article.iter("Sentence")]
    return title + " " + "".join(sentences)


def parse(xml_bytes: bytes) -> tuple[list[str], dict]:
    """XML から本則の条文を取り出し、条文のリストとメタ情報を返す。"""
    root = ET.fromstring(xml_bytes)
    body = root.find(".//LawBody")
    main = body.find("MainProvision")  # 本則だけを使う(附則は除く)
    lines = [article_text(a) for a in main.iter("Article")]
    lines = [l for l in lines if "削除" != l.split(" ", 1)[-1]]  # 本文が「削除」だけの条は除く
    meta = {
        "law_id": LAW_ID,
        "law_num": root.findtext(".//Law/LawNum", default=""),
        "law_title": body.findtext("LawTitle", default=""),
        "fetched_at": datetime.fromtimestamp(XML_PATH.stat().st_mtime, timezone.utc).isoformat(),
        "num_articles": len(lines),
        "num_chars": sum(len(l) + 1 for l in lines),
        "source": API_URL,
    }
    return lines, meta


def check_phase() -> tuple[list[str], dict]:
    """取得・分割・保存を行い、結果を返す。"""
    lines, meta = parse(fetch_xml())
    TXT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("保存しました: %s, %s", TXT_PATH, META_PATH)
    return lines, meta


def visualize(lines: list[str], meta: dict) -> None:
    """メタ情報と、条文の例、文字の種類数を表示する。"""
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    for l in lines[:NUM_LINES_TO_SHOW]:
        print(" ", l)
    text = "\n".join(lines)
    print(f"文字の種類(語彙数): {len(set(text))}")


def main() -> None:
    """データ準備を実行する。"""
    lines, meta = check_phase()
    visualize(lines, meta)


if __name__ == "__main__":
    main()
