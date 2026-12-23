# YUI-KV での変更点

元：[SqueezeAILab/MultipoleAttention](https://github.com/SqueezeAILab/MultipoleAttention) の `db65e51d`（Initial commit）。ブランチ `yui-kv/longbench`。YUI-KV の論文で、Multipole Attention との比較を元の実装の上で行うための変更です。どの変更も既定値では元の挙動のままです。

## 変更の一覧

| コミット | 変更 | 既定値（元の挙動） | テスト |
|---|---|---|---|
| Add a Llama path to the Multipole decoder | Llama のチェックポイントを Multipole の decoder（フォークの Qwen3 のコード）で読む。`Qwen3Config.qk_norm=False` で q_norm・k_norm を恒等にし、`multipoleattention/models.py` が Llama の設定から Qwen3 の設定を作る | `qk_norm=True` | `tests/test_llama_path.py` |
| Add mlp_chunk_size to run a long prefill MLP in pieces | 長い prefill の MLP を `mlp_chunk_size` トークンずつ計算する（128K を 48 GB に載せるため。デコードは変わらない） | `None`（分けない） | `tests/test_mlp_chunk.py` |
| Run the Multipole decode path at batch size > 1 | バッチ B の各系列を KV ヘッドの軸に畳み（`fold_batch`）、B×H 個のヘッドとしてクラスタリング・値の平均・重心の検索・置き換え・疎な注意を行う | B=1 は元と同じ計算 | `tests/test_batch.py` |
| Add an optional variance term to the centroid lookup | 重心の検索の順位付けに分散項を足す（下記）。`centroid_variance` で選ぶ | `"none"`（元のカーネルと同じ） | `tests/test_variance.py` |
| Use the A6000 block sizes on GPUs upstream does not list | 元はカーネルのタイルの大きさを GPU 名で選び、一覧にない GPU（RTX 6000 Ada、RTX 3090 など）では止まる。一覧にない計算能力 8.0 以上の GPU では A6000 の設定（64）を使う | 一覧にある GPU は元と同じ | `tests/test_block_sizes.py` |
| Fit the variance lookup kernel in 100 KB of shared memory | 分散項つきのカーネルだけ、パイプラインの段数を減らす（64 幅で 2、128 幅で 1） | 分散項なしは元の既定（3 段） | `tests/test_variance.py` |
| Make the GPU tests deterministic and runnable on unlisted GPUs | テストの補助（決定的なアルゴリズム、元のカーネルとの比較を一覧にない GPU でも行う） | – | – |
| Add a LongBench harness whose settings share one prefill | `LongBench/pred_longbench.py`（下記） | 新規 | `tests/test_pred_longbench.py` |
| Add an end-to-end decode speed and memory benchmark | `benchmark/benchmark_e2e.py`（下記） | 新規 | – |

## 分散項

元の重心の検索（`kernels.py` の `_fwd_centroid_simple_kernel_qk`、`kernel_wrappers.py` の `centroid_lookup`）は、KV ヘッドごとに、グループの $G$ 個のクエリヘッドで

$$S_c=\sum_{g=1}^{G}\frac{e^{\tilde\ell_{gc}}}{\sum_{c'}\lvert c'\rvert e^{\tilde\ell_{gc'}}},\qquad \tilde\ell_{gc}=\frac{\tilde q_g^\top\tilde\mu_c}{\sqrt d}$$

を求め、$S_c$ の降順にクラスタを取ります（チルダは、キーを位置 0・クエリを位置 2048 で回す元の RoPE の扱い）。累積のキー数が予算を超える最初のクラスタのスコアを閾値とし、それより厳密に大きいクラスタだけを読みます。

`centroid_variance` は次のとおりです。

| 値 | 中身 |
|---|---|
| `"none"`（既定） | 元のまま |
| `"lookup"` | $\tilde\ell_{gc}$ に $b_{gc}=\frac{1}{2d}\sum_j \tilde q_{gj}^2\sigma_{cj}^2$ を足して $S_c$ を求める。置き換えの重みは元のまま（$\lvert c\rvert e^{\tilde\ell_{gc}}$） |
| `"lookup+replacement"` | 順位付けに加え、置き換えの重みも $\lvert c\rvert e^{\tilde\ell_{gc}+b_{gc}}$ にする |

$\sigma_{cj}^2$ はクラスタ $c$ のキーの次元 $j$ の分散（メンバーの平均のまわりの母分散）です。重心と同じキー（RoPE をかけない位置 0 のキー）と同じラベルから、prefill のクラスタリングと生成中のクラスタの更新のたびに計算します（`modeling_qwen3.cluster_key_variances`）。fp32 で集計し、重心と同じ bf16 で持ちます。カーネルの中では $\tilde q_g\odot\tilde q_g$ と $\sigma_c^2$ の内積を、重心との内積と同じタイルの流れで足します。

## LongBench のハーネス（`LongBench/pred_longbench.py`）

元の `LongBench/pred.py` は LongBench v2（4 択、`THUDM/LongBench-v2`）用です。こちらは LongBench（`THUDM/LongBench`）の生成課題を、YUI-KV と同じ入力・同じ生成長で解くためのものです。

- 入力：`<data>/lb_<task>/validation.jsonl`（チャットテンプレート適用済み、LongBench の中央切り詰め済み）。そのままトークン化します（特殊トークンを足さない）。
- 生成長：narrativeqa・qasper 128、multifieldqa_en 64、gov_report 512、他 32（LongBench の `dataset2maxlen.json`）。
- 生成：貪欲法。EOS はトークナイザと生成設定の EOS（Llama-3.1 では 128001・128008・128009）。元の `pred.py` は温度 0.6 のサンプリングです。
- 設定（`multipoleattention/settings.py`）：`full`、`mpattn@<予算>`（置き換えあり、元の既定）、`sqattn@<予算>`（置き換えなし）、`mpattn+var@<予算>`、`sqattn+var@<予算>`、`mpattn+varmass@<予算>`。予算は元の `--percentiles_lst`。クラスタ数の割合 6.25%（`--percent_clusters`）と `--cluster_interval 128` は元の `run_centroid.sh` のとおりです。
- 1 問につき prefill は 1 回です。prefill（密な注意）の中でプロンプトのクラスタリング（必要なら値の平均とキーの分散も）を行い、最初のトークンはその logits から取ります。各設定は、KV キャッシュをプロンプトの長さに戻し、注意モジュールのクラスタの状態を prefill の直後に戻してから生成します。したがってどの設定も同じクラスタを使います。`tests/test_pred_longbench.py` は、この方法で得たトークン列が、設定ごとに別のモデルで一から生成したものと一致することを確かめます。
- 乱数：prefill の前（k-means の初期値）と各設定の生成の前（生成中のクラスタの更新）に `--seed` で種を設定します。ただし元の k-means は `scatter_add_` で浮動小数を足すので、同じ種でも実行ごとにビット単位では一致しません。
- 出力：1 問 1 行の JSON（各設定の予測、生成トークン数、時間、検索で選ばれたキー数の平均）。採点は呼び出し側で行います。

## 速度とメモリのベンチ（`benchmark/benchmark_e2e.py`）

YUI-KV の比較で使った計測（再現実験の `mp_perf.py`）を、このフォークのコードで行うものです。設定・長さ・バッチ（同じプロンプトの B 個の複製）ごとに、prefill の時間と GPU のピーク、索引の構築の GPU 時間（クラスタリング・値の平均・キーの分散）、KV と注意モジュールが持つ状態（重心・ラベル・クラスタの大きさ・値の平均・キーの分散・RoPE のキャッシュ）の大きさ、デコード 1 ステップの時間（4 ステップの空回しのあと 64 ステップ × 4 回の中央値）とその GPU のピーク、プロファイラによる内訳、カーネル単体の時間を記録します。

## 変えていないもの

- k-means（8192 トークンのブロックごと、Lloyd 法 10 回、`randperm` の初期値）、クラスタ数（トークン数の 6.25%）、sink 10、末尾の窓（128〜256 トークン）、生成中のクラスタの更新（128 トークンごと）、RoPE の扱い（キーは位置 0、検索のクエリは位置 2048）。
- 選択の規則：境界のクラスタは丸ごと落とすので、読むキーは予算以下です。予算がクラスタ全体のキー数以上のときも、スコア最小のクラスタは落ちます（閾値の比較が厳密な不等号のため）。
- 置き換え（`centroid_replacement_kernel`）と疎な注意のカーネル。
- prefill は密な注意（FlashAttention-2）。

## 動作の確認

`python -m pytest -q tests/`（GPU のテストは計算能力 8.0 以上の GPU、Llama-3.1 のテストは環境変数 `LLAMA31` にチェックポイントのディレクトリ）。`8d7e0c2` で RTX A6000・RTX 3090 の両方で 23 件すべて通りました（A100 では、バッチ 2 の厳密な比較を除くテストを途中の版で確認）。

## 実行上の注意

- 元の k-means の距離（`kmeans_ops_sequential._sq_euclid`）は `torch.compile(mode="reduce-overhead")`（CUDA graph trees）です。`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` のもとで長さの違うプロンプトを多数続けると、`Expected curr_block->next == nullptr` で止まります（PyTorch 2.7.1 で確認）。LongBench のように長さの違う入力を続けて流すときは、この設定を外してください。1 つの長さだけを測る速度のベンチでは起きていません。
- 元のコードはバッチの系列がすべて同じ長さであることを前提にしています（パディングなし）。バッチ B の KV はすべて GPU に置くので、32K・B=8 の Llama-3.1-8B は 48 GB の GPU に載りません（KV だけで 32 GiB）。
