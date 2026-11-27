"""漢数字(条文番号など)→ 算用数字 の変換を Seq2seq で学習する。
   Attention なし / あり を比較し、Attention の重みを可視化する。"""
import random, time, torch, torch.nn as nn, torch.nn.functional as F
random.seed(0); torch.manual_seed(0)

# ---------- データ:漢数字 ⇔ 算用数字 ----------
D = "〇一二三四五六七八九"
def kanji_under_10000(n):
    s = ""
    for val, unit in [(1000, "千"), (100, "百"), (10, "十")]:
        q, n = divmod(n, val)
        if q: s += ("" if q == 1 else D[q]) + unit
    return s + (D[n] if n else "")
def to_kanji(n):
    oku, rest = divmod(n, 10**8)
    man, rest = divmod(rest, 10**4)
    return ((kanji_under_10000(oku) + "億" if oku else "")
            + (kanji_under_10000(man) + "万" if man else "")
            + kanji_under_10000(rest))

SRC_CH = list("一二三四五六七八九十百千万億")
TGT_CH = list("0123456789")
PAD, BOS, EOS = 0, 1, 2
src_stoi = {c: i + 3 for i, c in enumerate(SRC_CH)}
tgt_stoi = {c: i + 3 for i, c in enumerate(TGT_CH)}
tgt_itos = {i: c for c, i in tgt_stoi.items()}
SV, TV = len(SRC_CH) + 3, len(TGT_CH) + 3

def sample():
    k = random.randint(1, 12)                       # 桁数を一様に選ぶ(短い数も長い数も同じ割合で)
    n = random.randint(10 ** (k - 1), 10 ** k - 1)
    return to_kanji(n), str(n)

def encode(pairs):
    #アライメント：各バッチに長さが違うデータの長さを揃える
    S = max(len(s) for s, _ in pairs) + 1
    T = max(len(t) for _, t in pairs) + 2
    src = torch.full((len(pairs), S), PAD); tgt = torch.full((len(pairs), T), PAD)
    for i, (s, t) in enumerate(pairs):
        ids = [src_stoi[c] for c in s] + [EOS]; 
        src[i, :len(ids)] = torch.tensor(ids)
        ids = [BOS] + [tgt_stoi[c] for c in t] + [EOS]; 
        tgt[i, :len(ids)] = torch.tensor(ids)
    return src, tgt

# ---------- モデル ----------
class Seq2Seq(nn.Module):
    def __init__(self, use_attn, d=64, h=128):
        super().__init__()
        self.use_attn = use_attn
        self.src_emb, self.tgt_emb = nn.Embedding(SV, d, padding_idx=PAD), nn.Embedding(TV, d, padding_idx=PAD)
        #batch_first
        #RNNは時刻ごとに順番に計算するので、「時刻 t の全バッチ分のデータ」がメモリ上でまとまっている (L, N, 次元) の並びが、
        #計算上は扱いやすかったという歴史的な理由です。
        #一方、データを作るときは「1サンプルずつ」用意して積み重ねることが多く、
        #nn.Embedding や nn.Linear など他の層もバッチを先頭に置く習慣があるので、
        #実際には batch_first=True を指定する人が多いです。(N, L, 次元)
        #これまでのコード（CharLSTM など）もすべて True にしていました。
        self.enc = nn.GRU(d, h, batch_first=True)
        self.dec = nn.GRUCell(d + (h if use_attn else 0), h)
        self.out = nn.Linear(h * (2 if use_attn else 1), TV)

    def encode(self, src):
        mask = src != PAD
        lengths = mask.sum(1)
        # PAD を読ませないように pack する(読ませると最終状態が PAD の数に左右される)
        packed = nn.utils.rnn.pack_padded_sequence(self.src_emb(src), lengths, batch_first=True, enforce_sorted=False)

        #hT の形 = (RNNの層の数 × 方向の数, バッチサイズ, hidden_size), 
        H, hT = self.enc(packed)
        H, _ = nn.utils.rnn.pad_packed_sequence(H, batch_first=True, total_length=src.size(1))
        return H, hT[0], mask                           # H: 全時刻のエンコーダ状態 (B,S,h)

    def attend(self, s, H, mask):
        scores = torch.einsum("bh,bsh->bs", s, H)       # 内積スコア(Luong の dot attention)
        scores = scores.masked_fill(~mask, float("-inf"))
        a = scores.softmax(-1)                          # Attention の重み (B,S)
        ctx = torch.einsum("bs,bsh->bh", a, H)          # 文脈ベクトル = 重み付き平均
        return ctx, a

    def step(self, y_prev, s, ctx, H, mask):
        inp = self.tgt_emb(y_prev)
        if self.use_attn: inp = torch.cat([inp, ctx], -1)
        s = self.dec(inp, s)
        if self.use_attn:
            ctx, a = self.attend(s, H, mask)
            logits = self.out(torch.cat([s, ctx], -1))
        else:
            a, logits = None, self.out(s)
        return logits, s, ctx, a

    def forward(self, src, tgt):                        # Teacher forcing
        H, s, mask = self.encode(src)
        ctx = torch.zeros_like(s); logits = []
        for t in range(tgt.size(1) - 1):
            lg, s, ctx, _ = self.step(tgt[:, t], s, ctx, H, mask)
            logits.append(lg)
        return torch.stack(logits, 1)

    @torch.no_grad()
    def greedy(self, src, max_len=14):
        H, s, mask = self.encode(src)
        ctx = torch.zeros_like(s); 
        y = torch.full((src.size(0),), BOS)
        outs, attns = [], []
        for _ in range(max_len):
            lg, s, ctx, a = self.step(y, s, ctx, H, mask)
            y = lg.argmax(-1); outs.append(y); attns.append(a)
        return torch.stack(outs, 1), attns

def decode(ids):
    s = ""
    for i in ids.tolist():
        if i == EOS: break
        s += tgt_itos.get(i, "?")
    return s

def train_phase(results):
    # ---------- 学習と評価 ----------
    test = [sample() for _ in range(1000)]
    test_src, _ = encode(test)
    epochs = 4001
    for use_attn in [False, True]:
        torch.manual_seed(0); random.seed(0)
        model = Seq2Seq(use_attn)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        t0 = time.perf_counter()

        for step in range(epochs):
            src, tgt = encode([sample() for _ in range(64)])
            logits = model(src, tgt)
            loss = F.cross_entropy(logits.reshape(-1, TV), tgt[:, 1:].reshape(-1), ignore_index=PAD)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

            if step%400 == 0:
                #print("src: ", src)                
                #print(f"step:{step:3d}, train_loss:{loss.item():.3f}")
                pass
            
        model.eval()
        pred, _ = model.greedy(test_src)
        preds = [decode(p) for p in pred]
        by_len = {}

    
        for (s, t), p in zip(test, preds):
            k = "1-4桁" if len(t) <= 4 else ("5-8桁" if len(t) <= 8 else "9-12桁")
            by_len.setdefault(k, []).append(p == t)

        
        name = "Attention あり" if use_attn else "Attention なし"
        acc = sum(p == t for (_, t), p in zip(test, preds)) / len(test)
        detail = "  ".join(f"{k}: {sum(v)/len(v):.1%}(n={len(v)})" for k, v in sorted(by_len.items()))
        print(f"{name}: 完全一致 {acc:.1%}   {detail}   ({time.perf_counter()-t0:.0f}秒)")
        results[use_attn] = model
    return results
    
def val_phase(results):
    # ---------- Attention の重みを見る ----------
    model = results[True]
    for kanji in ["四百十五", "七百九", "三千二百万五十一", "八億六百万七千三"]:
        src, _ = encode([(kanji, "0")])
        pred, attns = model.greedy(src)
        out = decode(pred[0])
        print(f"\n{kanji} → {out}")
        print("      " + " ".join(f"{c:>2}" for c in kanji + "$"))

        for t, ch in enumerate(out):
            row = attns[t][0][:len(kanji) + 1]
            print(f"  {ch} : " + " ".join(f"{int(v*99):2d}" if v > 0.05 else " ." for v in row))
        
if __name__ == "__main__":
    results = {}    
    results = train_phase(results)
    val_phase(results)
    
    

    
