"""第8回 基礎1:4種類のモデルの Attention マスクを表示する
実行方法:review_nlp_dl フォルダで
    .venv/bin/python dir_lesson_nlp_dl/code/answers/lesson8_q1_masks.py
"""
import torch

# ==================== 設定 ====================
SEQ_LEN    = 4   # 系列の長さ
PREFIX_LEN = 2   # プレフィックス LM の入力部分の長さ
SEE, HIDE  = "■", "□"  # 見る/見ない

# ==================== マスクを作る ====================
def bert_mask(n):
    """双方向:すべて見る"""
    return torch.ones(n, n, dtype=torch.bool)

def gpt_mask(n):
    """因果:自分と左だけ見る(下三角)"""
    return torch.tril(torch.ones(n, n, dtype=torch.bool))

def prefix_mask(n, p):
    """入力部分(先頭 p 列)は全員から見え、残りは因果"""
    m = gpt_mask(n)
    m[:, :p] = True
    return m

def cross_mask(n_dec, n_enc):
    """デコーダの各位置は、エンコーダの全位置を見る"""
    return torch.ones(n_dec, n_enc, dtype=torch.bool)

def show(title, m):
    """行=見る側(クエリ)、列=見られる側(キー)で表示する"""
    print(f"\n{title}")
    for row in m:
        print("  " + " ".join(SEE if v else HIDE for v in row))

# ==================== 確認 ====================
def check_phase():
    """各マスクの性質を確かめる"""
    assert bert_mask(SEQ_LEN).all()
    assert not gpt_mask(SEQ_LEN).triu(1).any()           # 右上(未来)は見ない
    pm = prefix_mask(SEQ_LEN, PREFIX_LEN)
    assert pm[0, 1] and not pm[0, 2]                       # 入力1は入力2を見るが出力は見ない
    print("確認OK")

def visualize():
    show("(a) BERT", bert_mask(SEQ_LEN))
    show("(b) GPT", gpt_mask(SEQ_LEN))
    show(f"(c) プレフィックス LM(入力{PREFIX_LEN}+出力{SEQ_LEN-PREFIX_LEN})", prefix_mask(SEQ_LEN, PREFIX_LEN))
    show("(d-1) T5 エンコーダの自己注意", bert_mask(SEQ_LEN))
    show("(d-2) T5 デコーダの自己注意", gpt_mask(SEQ_LEN))
    show("(d-3) T5 クロスアテンション(行=デコーダ、列=エンコーダ)", cross_mask(SEQ_LEN, SEQ_LEN))

def main():
    check_phase()
    visualize()

if __name__ == "__main__":
    main()
