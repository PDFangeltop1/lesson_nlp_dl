# 法律系LLM開発のための NLP 講義:全30回カリキュラム

CS224N(2026年冬学期)の内容をもとに、法律系LLMの開発に必要な順序で再構成したもの。

## 区分

- **復習**:cs224d(2015)で学んだ内容の確認と、その後の変化
- **深くやる**:法律系LLMの開発で直接使う。数式・実装まで理解する
- **深くやる・プロジェクト兼用**:講義で作るものを、そのまま法律の RAG デモ(最終プロジェクト)の部品にする

2026-12-18 に全20回から全30回に組み直した。第13回以降は全部「深くやる」(「理解しておく」の回はなくした)。

## 目次

| 回 | テーマ | 区分 | 目安時間 | 講義ファイル | 回答 |
|---|---|---|---|---|---|
| 1 | Word Vectors(word2vec、Negative Sampling、GloVe、評価) | 復習 | 6時間 | [lesson01_word_vectors.md](lessons/lesson01/lesson01_word_vectors.md) | [lesson1_answers.md](lessons/lesson01/lesson1_answers.md) |
| 2 | ニューラルネットとBackprop(行列微分、初期化、最適化) | 復習 | 8時間 | [lesson2_neural_networks_backprop.md](lessons/lesson02/lesson2_neural_networks_backprop.md) | [lesson2_answers.md](lessons/lesson02/lesson2_answers.md) |
| 3 | 言語モデルとRNN・LSTM(勾配消失、パープレキシティ) | 復習 | 8時間 | [lesson3_language_models_rnn.md](lessons/lesson03/lesson3_language_models_rnn.md) | [lesson3_answers.md](lessons/lesson03/lesson3_answers.md) |
| 4 | Seq2seq と Attention の誕生 | 復習から次の段階へ | 8時間 | [lesson4_seq2seq_attention.md](lessons/lesson04/lesson4_seq2seq_attention.md) | [lesson4_answers.md](lessons/lesson04/lesson4_answers.md) |
| 5 | Self-Attention の仕組み(Q/K/V、スケーリング、マスク) | 深くやる | 10時間 | [lesson5_self_attention.md](lessons/lesson05/lesson5_self_attention.md) | [lesson5_answers.md](lessons/lesson05/lesson5_answers.md) |
| 6 | Transformer ブロック全体(Multi-head、FFN、LayerNorm、残差、位置符号化、RoPE) | 深くやる | 12時間 | [lesson6_transformer_block.md](lessons/lesson06/lesson6_transformer_block.md) | [lesson6_answers.md](lessons/lesson06/lesson6_answers.md) |
| 7 | ミニGPTの実装(PyTorchで一から書く) | 深くやる | 20時間 | [lesson7_mini_gpt.md](lessons/lesson07/lesson7_mini_gpt.md) | [lesson7_answers.md](lessons/lesson07/lesson7_answers.md) |
| 8 | 事前学習モデルの系譜(BERT、GPT、T5、Llama) | 深くやる | 10時間 | [lesson8_pretrained_models.md](lessons/lesson08/lesson8_pretrained_models.md) | [lesson8_answers.md](lessons/lesson08/lesson8_answers.md) |
| 9 | 生成とデコーディング(greedy、温度、top-p、KVキャッシュ) | 深くやる | 8時間 | [lesson9_decoding.md](lessons/lesson09/lesson9_decoding.md) | [lesson9_answers.md](lessons/lesson09/lesson9_answers.md) |
| 10 | SFT(指示チューニング、データの作り方) | 深くやる | 12時間 | [lesson10_sft.md](lessons/lesson10/lesson10_sft.md) | [lesson10_answers.md](lessons/lesson10/lesson10_answers.md) |
| 10b | 補講:オープンモデル Qwen2.5-0.5B で SFT(MPS での学習、部分的な記憶の測り方) | 補講 | 6時間 | [lesson10b_qwen_sft.md](lessons/lesson10b/lesson10b_qwen_sft.md) | [lesson10b_answers.md](lessons/lesson10b/lesson10b_answers.md) |
| 10c | 補講:同じ SFT を 4 つのオープンモデル(llm-jp-3-440m・150m、Sarashina2.2、Qwen)で比べる(交絡の確かめ方、MPS のメモリ)。大きさの比較:8 モデルで課題B を全部の条文で測る | 補講 | 5時間 | [lesson10c_model_compare.md](lessons/lesson10c/lesson10c_model_compare.md) | [lesson10c_answers.md](lessons/lesson10c/lesson10c_answers.md) |
| 10d | 補講:課題D を 4 つの実験で詳しく調べる(記憶と文脈、どちらに従うか、lost in the middle) | 補講 | 4時間 | 本文 [lesson10d_d_task_analysis.md](lessons/lesson10d/lesson10d_d_task_analysis.md)、実行の記録 [lesson10d_d_task_analysis_run.md](lessons/lesson10d/lesson10d_d_task_analysis_run.md) | [lesson10d_answers.md](lessons/lesson10d/lesson10d_answers.md) |
| 11 | RLHF と DPO(報酬モデル、PPO、DPOの導出) | 深くやる | 14時間 | [lesson11_rlhf_dpo.md](lessons/lesson11/lesson11_rlhf_dpo.md) | [lesson11_answers.md](lessons/lesson11/lesson11_answers.md) |
| 11b | 補講:オープンモデル(llm-jp-3-440m・Sarashina2.2)で DPO(chosen まで下がる問題、SFT との比較、報酬モデルと Best-of-8、評価データを増やして確かめる) | 補講 | 5時間 | 本文 [lesson11b_open_lm_dpo.md](lessons/lesson11b/lesson11b_open_lm_dpo.md)、実行の記録 [lesson11b_open_lm_dpo_run.md](lessons/lesson11b/lesson11b_open_lm_dpo_run.md) | |
| 12 | Prompting(Few-shot、CoT、プロンプト設計) | 深くやる | 6時間 | [lesson12_prompting.md](lessons/lesson12/lesson12_prompting.md) | |
| 13 | LoRA・PEFT(低ランク近似、アダプター、QLoRA の考え方) | 深くやる | 10時間 | | |
| 14 | 量子化と効率的な推論(int8/int4、GPTQ・AWQ、投機的デコーディング、PagedAttention) | 深くやる | 10時間 | | |
| 15 | 埋め込みと対照学習(Sentence-BERT、InfoNCE、ハードネガティブ) | 深くやる・プロジェクト兼用 | 10時間 | | |
| 16 | 検索(BM25、ベクトル検索、ハイブリッド、リランキング) | 深くやる・プロジェクト兼用 | 10時間 | | |
| 17 | RAG の基本(チャンク分割、根拠つき回答、「条文からは判断できない」) | 深くやる・プロジェクト兼用 | 12時間 | | |
| 18 | RAG の発展(クエリの書き換え、複数の条文をたどる、長い文脈との比較) | 深くやる・プロジェクト兼用 | 10時間 | | |
| 19 | 評価(検索と回答の指標、LLM-as-judge、法律の評価セットの設計) | 深くやる・プロジェクト兼用 | 12時間 | | |
| 20 | エージェントとツール使用(ReAct、Function calling) | 深くやる・プロジェクト兼用 | 10時間 | | |
| 21 | MCP とエージェントの設計・評価 | 深くやる・プロジェクト兼用 | 8時間 | | |
| 22 | スケーリング則と事前学習のデータ(Chinchilla、データの選び方と重複の除去) | 深くやる | 10時間 | | |
| 23 | 学習のシステム(混合精度、データ並列・モデル並列、FlashAttention) | 深くやる | 10時間 | | |
| 24 | Mixture of Experts(ルーター、負荷の分散、DeepSeek-MoE) | 深くやる | 10時間 | | |
| 25 | 長い文脈と、Transformer 以外の構造(RoPE の外挿、Mamba・状態空間モデル) | 深くやる | 10時間 | | |
| 26 | 推論モデル1(CoT、Self-Consistency、テスト時の計算、プロセス報酬) | 深くやる | 10時間 | | |
| 27 | 推論モデル2(GRPO、DeepSeek-R1) | 深くやる | 12時間 | | |
| 28 | トークナイズと多言語(BPE、Unigram、日本語の法律文書) | 深くやる | 10時間 | | |
| 29 | 解釈性(probing、logit lens、attention の分析、SAE の入り口) | 深くやる | 10時間 | | |
| 30 | マルチモーダル・安全性・リスクと、法律 LLM の全体設計 | 深くやる | 10時間 | | |

| 第1〜12回と補講10b・10c・10d・11b | 約142時間 |
|---|---|
| 第13〜30回 | 約184時間 |
| 合計(第1〜30回) | 約326時間 |
| 最終プロジェクトの残り(第15〜21回で作った RAG デモの仕上げ、画面、公開、ブログ) | 10〜20時間 |
| **総計** | **約336〜346時間** |

### 目安時間について

- 1回あたり「講義を読む → サンプルコードを動かす → 確認問題を解く」までを含めた時間。
- 第7回(ミニGPT)、第11回(RLHF・DPO)、第17回(RAG の基本)、第19回(評価)、第27回(GRPO)は実装と導出が多いので長めに見積もっている。
- 第15〜21回は、講義で作るものをそのまま最終プロジェクトの RAG デモにする。そのため最終プロジェクトの時間は、仕上げの分だけにしている。
- 残りの第13〜30回は、勉強に週10〜15時間を使うとして、3〜5か月が目安。
- 第21回が終わった時点で、第22〜30回を同じ深さで続けるかを見直す。
- 重い実験(MoE、GRPO など)は、まず手元のミニGPT で試し、オープンモデル(Qwen2.5)は必要なところだけで使う。
- 英語の論文を原文で読み込む場合や、オープンモデルの実験が長引く場合は、さらに時間がかかる。

## ファイル構成

- `lessonN_*.md`:各回の講義(数式・サンプルコード・確認問題)
- `lessonN_*_run.md`:実行の記録(コマンド・設定・ログ・全部の数字)。補講10d・11b と、これからの講義は、本文と分けている
- `lessonN_answers.md`:確認問題への回答と解説
- `code/lecture/`:講義本文のサンプルコード
- `code/answers/`:確認問題の解答コード(どちらも実行確認済み)
- 実行環境:`review_nlp_dl/.venv`(`review_nlp_dl` フォルダで `.venv/bin/python dir_lesson_nlp_dl/code/lecture/xxx.py` を実行)
