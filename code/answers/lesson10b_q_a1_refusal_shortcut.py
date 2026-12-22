"""補講10b 応用1:拒否の近道(「枝番号の形なら拒否」)を確かめる。学習はせず、保存したモデルの評価だけ。

SFT学習 のグループ(答えの本文を学習で見た条文)のうち、
- 枝番号の条文(例:第三百九十八条の二)すべて
- 枝番号でない条文から、同じ数をランダムに選んだもの
に課題A の質問(「〇〇条の条文は。」)をして、拒否した割合と正解率を比べる。
学習で答えを見た条文なので、本来はどちらも拒否してはいけない。枝番号のほうだけ拒否が多ければ、近道の証拠になる。

実行方法:review_nlp_dl フォルダで(1 回に 1 つのモデル。同時に回さない)
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10b_q_a1_refusal_shortcut.py --config dir_lesson_nlp_dl/configs/lesson10b/qwen_sft/4_mask.yaml
    (3_nomask.yaml・5_mask_mix.yaml も同じ。学習済みのモデル save_dir を読む)
結果は data/lesson10b_answers_results/q_a1/<YAML の名前>.json に保存する。
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.paths import path_of  # noqa: E402
from common.config import parse_args, load_config  # noqa: E402
from common.cfg.legal_sft import build_sft_data_abcd, task_a  # noqa: E402
from common.cfg.open_lm import init_device, load_model, load_tokenizer, generate  # noqa: E402
from common.cfg.legal_eval import is_refusal, score  # noqa: E402

OUT_DIR = "data/lesson10b_answers_results/q_a1"   # 結果の置き場所(dir_lesson_nlp_dl からの相対パス)


def split_groups(train_g: list, seed: int) -> dict:
    """SFT学習 の条文を、枝番号すべてと、同じ数の枝番号でない条文に分ける。"""
    branch = [(h, b) for h, b in train_g if "の" in h]
    plain = [(h, b) for h, b in train_g if "の" not in h]
    return {"枝番号": branch, "枝番号でない": random.Random(seed).sample(plain, len(branch))}


def evaluate(model, tok, items: list, cfg) -> dict:
    """課題A の質問をして、拒否の割合・正解率と、拒否した条番号を返す。"""
    prompts = [task_a(h, b, cfg)[0] for h, b in items]
    outs = generate(model, tok, prompts, cfg.eval.max_new_a, cfg)
    refused = [h for (h, _), o in zip(items, outs) if is_refusal(o)]
    correct = sum(score("A", h, b, o, cfg) for (h, b), o in zip(items, outs))
    return {"n": len(items), "refuse": len(refused) / len(items), "correct": correct / len(items),
            "refused_heads": refused}


def main() -> None:
    """YAML の save_dir のモデルを読み、2 つのグループで拒否の割合を測って保存する。"""
    config, _, _ = parse_args(sys.argv[1:])
    cfg = load_config(config)[0]
    init_device(cfg)
    data = build_sft_data_abcd(cfg)
    groups = split_groups(data["groups"]["SFT学習"], cfg.seed)
    save_dir = path_of(cfg.paths.models_dir) / cfg.save_dir
    print(f"モデル {save_dir}(設定 {cfg.setting})")
    t0 = time.time()
    tok = load_tokenizer(str(save_dir), cfg)
    model = load_model(str(save_dir), cfg).eval()
    res = {"setting": cfg.setting, "config": str(config)}
    for g, items in groups.items():
        r = evaluate(model, tok, items, cfg)
        res[g] = r
        print(f"  {g:8s} {r['n']}条  拒否 {r['refuse']:.0%}  正解 {r['correct']:.0%}  拒否した条:{' '.join(r['refused_heads'])}")
    out = path_of(OUT_DIR) / f"{config.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"保存 {out}({(time.time() - t0) / 60:.1f} 分)")


if __name__ == "__main__":
    main()
