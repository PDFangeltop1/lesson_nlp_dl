# 法律系LLM開発のための NLP 講義:全20回カリキュラム

CS224N(2026年冬学期)の内容をもとに、法律系LLMの開発に必要な順序で再構成したもの。

## 区分

- **復習**:cs224d(2015)で学んだ内容の確認と、その後の変化
- **深くやる**:法律系LLMの開発で直接使う。数式・実装まで理解する
- **理解しておく**:仕組みと要点を押さえる。必要になったら深掘りする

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
| 10b | 補講:オープンモデル Qwen2.5-0.5B で SFT(MPS での学習、部分的な記憶の測り方) | 補講 | 6時間 | [lesson10b_qwen_sft.md](lessons/lesson10b/lesson10b_qwen_sft.md) | |
| 11 | RLHF と DPO(報酬モデル、PPO、DPOの導出) | 深くやる | 14時間 | [lesson11_rlhf_dpo.md](lessons/lesson11/lesson11_rlhf_dpo.md) | [lesson11_answers.md](lessons/lesson11/lesson11_answers.md) |
| 12 | Prompting(Few-shot、CoT、プロンプト設計) | 深くやる | 6時間 | [lesson12_prompting.md](lessons/lesson12/lesson12_prompting.md) | |
| 13 | LoRA・PEFT(理論、実装、QLoRA) | 深くやる | 12時間 | | |
| 14 | RAG(検索、埋め込み、チャンク分割、判例・条文の検索) | 深くやる | 16時間 | | |
| 15 | Agents とツール使用(ReAct、Function calling) | 深くやる | 10時間 | | |
| 16 | 評価(ベンチマーク、LLM-as-judge、法律評価セットの設計) | 深くやる | 12時間 | | |
| 17 | 事前学習のスケーリング・データ・システム | 理解しておく | 6時間 | | |
| 18 | 推論モデル(Self-Consistency、プロセス報酬、R1、テスト時の計算) | 理解しておく | 6時間 | | |
| 19 | トークナイズと多言語(BPE、日本語の法律文書) | 理解しておく | 5時間 | | |
| 20 | 解釈性・マルチモーダル・リスク、法律LLMの全体設計 | 理解しておく | 6時間 | | |

| 合計(第1〜20回) | 約195時間 |
|---|---|
| 最終プロジェクト(法律ドメインの RAG + LoRA + 評価セット) | 40〜60時間 |
| **総計** | **約235〜255時間** |

### 目安時間について

- 1回あたり「講義を読む → サンプルコードを動かす → 確認問題を解く」までを含めた時間。
- 第7回(ミニGPT)、第14回(RAG)、第11回(RLHF・DPO)は実装と導出が多いので長めに見積もっている。
- 週10時間なら約6か月、週20時間なら約3か月が目安。
- 英語の論文を原文で読み込む場合や、GPU が必要な実験(第10・11・13回)をクラウドで行う場合は、さらに時間がかかる。

## ファイル構成

- `lessonN_*.md`:各回の講義(数式・サンプルコード・確認問題)
- `lessonN_answers.md`:確認問題への回答と解説
- `code/lecture/`:講義本文のサンプルコード
- `code/answers/`:確認問題の解答コード(どちらも実行確認済み)
- 実行環境:`review_nlp_dl/.venv`(`review_nlp_dl` フォルダで `.venv/bin/python dir_lesson_nlp_dl/code/lecture/xxx.py` を実行)
