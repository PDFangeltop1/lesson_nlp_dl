"""第10回 基礎3(a):推論で「回答 」の空白を落とすと、SFT 後のモデルの答えがどう変わるかを調べる。
使うモデルは講義で保存した「マスクあり+混合」の SFT モデル(models/lesson10/lesson10_sft.pt)。
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson10_q3_template_space.py --config dir_lesson_nlp_dl/configs/lesson10_answers/q3/template_space.yaml
結果は data/lesson10_answers_results/q3/<YAML の名前>/ に保存する。
"""
from __future__ import annotations

import sys
from pathlib import Path
from collections import Counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lecture"))  # lecture/ を足す(講義のファイルを読むため)
import lesson10_sft as s  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ を足す(common を読むため)
from common.config import setup  # noqa: E402
from common.paths import path_of  # noqa: E402
from common.results import save_result  # noqa: E402
from common.cfg.legal_sft import task_b, task_c, build_sft_data  # noqa: E402  第10回の部品
from common.cfg.minigpt import MiniGPT  # noqa: E402



def load_sft(cfg) -> tuple[MiniGPT, dict, list]:
    """講義で保存した SFT モデルを読み込む。"""
    ckpt = torch.load(path_of(cfg.paths.models_dir) / cfg.sft_path)
    model = MiniGPT(len(ckpt["vocab"]), cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    vocab = ckpt["vocab"]
    return model, {c: i for i, c in enumerate(vocab)}, vocab


def run(model, prompts: list[str], stoi: dict, itos: list, drop_space: bool, cfg) -> list[str]:
    """プロンプトの末尾の空白を落とす/落とさないで生成する。"""
    outs = []
    for p in prompts:
        q = p[:-1] if drop_space else p
        assert not drop_space or p.endswith(" ")
        outs.append(s.answer(model, q, stoi, itos, cfg))
    return outs


@torch.no_grad()
def check_phase(model, data: dict, stoi: dict, itos: list, cfg) -> dict:
    """課題B の正解率、架空の条番号の拒否率、1文字目の分布を、空白あり/なしで比べる。"""
    GROUP, EVAL_N, NUM_SHOW, TOP_FIRST, SHOW_CHARS = cfg.group, cfg.eval_n, cfg.num_show, cfg.top_first, cfg.show_chars
    REFUSAL, out = cfg.sft.refusal, {}
    arts = data["groups"][GROUP][:EVAL_N]
    b_prompts = [task_b(h, b, cfg)[0] for h, b in arts]
    c_prompts = [task_c(f, cfg)[0] for f in data["fake_eval"]]
    for drop in [False, True]:
        name = "空白なし「…回答」" if drop else "空白あり「…回答 」(学習と同じ)"
        b_out = run(model, b_prompts, stoi, itos, drop, cfg)
        c_out = run(model, c_prompts, stoi, itos, drop, cfg)
        b_acc = sum(o == h for o, (h, _) in zip(b_out, arts)) / len(arts)
        b_strip = sum(o.strip() == h for o, (h, _) in zip(b_out, arts)) / len(arts)
        refuse = sum(o == REFUSAL for o in c_out) / len(c_out)
        refuse_strip = sum(o.strip() == REFUSAL for o in c_out) / len(c_out)
        first = Counter(repr(o[:1]) for o in b_out + c_out).most_common(TOP_FIRST)
        print(f"\n=== {name} ===")
        print(f"  課題B 正解({GROUP} {len(arts)} 条): {b_acc:.0%}(前後の空白を除くと {b_strip:.0%})")
        print(f"  架空の条番号の拒否({len(c_out)} 個): {refuse:.0%}(前後の空白を除くと {refuse_strip:.0%})")
        print(f"  生成の1文字目(多い順): {first}")
        for p, o in list(zip(c_prompts, c_out))[:NUM_SHOW]:
            print(f"    入力「{p[:-1] if drop else p}」→ 出力「{o[:SHOW_CHARS]}」")
        out[name] = {"b_acc": b_acc, "b_strip": b_strip, "refuse": refuse, "refuse_strip": refuse_strip, "first": first}
    return out


def visualize() -> None:
    """今回は図を作らない。"""


def main() -> None:
    """読み込みと比較を実行して保存する。"""
    cfg, run_dir = setup()
    torch.manual_seed(cfg.seed)
    model, stoi, itos = load_sft(cfg)
    data = build_sft_data(cfg, LOG_FLAG=False)
    save_result(run_dir, check_phase(model, data, stoi, itos, cfg))
    visualize()


if __name__ == "__main__":
    main()
