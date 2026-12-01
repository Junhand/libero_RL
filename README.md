# libero_RL: 学習済みのロボット用モデルを、強化学習で改善する

カメラ画像と指示文を見てロボットアームを動かすモデル(VLA: Vision-Language-Action モデル)を、**RECAP**・**STEAM**・**RL Token** の 3 つの手法で改善し、シミュレータ(LIBERO)で成功率を比べた実験のリポジトリ。

| 項目 | 内容 |
|---|---|
| タスク | LIBERO-10 の Task 0:「put both the alphabet soup and the tomato sauce in the basket」(アルファベットスープの缶とトマトソースの、**両方**をカゴに入れる) |
| 改善するモデル | smolVLA([`lerobot/smolvla_libero`](https://huggingface.co/lerobot/smolvla_libero)、約 0.5B パラメータ) |
| 指標 | `success_once`:固定の初期状態 50 個を 1 回ずつ動かし、一度でも成功した割合(最大 520 ステップ) |
| 基盤 | [RLinf](https://github.com/RLinf/RLinf)(submodule `RLinf/`)+ このリポジトリのパッチ(`patches/rlinf/`) |

**目次**: [結果](#結果) / [動画](#動画で見る手法の効果) / [手法の比較](#手法の比較) / [実行手順](#実行手順) / [うまくいかないとき](#うまくいかないとき) / [詳しい資料](#詳しい資料)

## 結果

| モデル | 手法 | 成功率 | ベース比 |
|---|---|---:|---:|
| π₀.₅ | SFT(few-shot) | 48.8% | — |
| π₀.₅ | RECAP(1 iteration) | 66.5% | +17.7 pt |
| smolVLA | ベース(追加の学習なし) | 40.0% | — |
| smolVLA | RECAP(最良) | 50.0% | +10.0 pt |
| smolVLA | STEAM(最良) | 52.0% | +12.0 pt |
| smolVLA | **RL Token(最良)** | **74.0%** | **+34.0 pt** |

- π₀.₅ の 2 行は [RLinf のチュートリアル](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/recap.html)の記載値(このリポジトリでは再現していない)。
- smolVLA は、各 50 エピソード。RECAP・STEAM は計算コストが大きいため、方策の学習は途中の checkpoint(目標 30,000 step に対し、2,000 step 前後)。
- **計算資源が少ない条件では、smolVLA では RL Token が最良**(40% → 74%)。

**数値を読むときの注意**

- 50 エピソードの標準誤差は約 7 pt。**RECAP の 50%、STEAM の 52% は、ベース 40% との差が統計的に有意ではない**。いずれも、複数の条件のうちの最良値。
- RECAP の 50% と STEAM の 52% は、評価時に条件プロンプト `Advantage: positive` を**付けずに**測った値(付けた場合は、RECAP 48%、STEAM の条件付き SFT のモデルは 42%)。STEAM の 52% のモデルは、最後の 450 step を positive のフレームだけで学習した。
- RL Token の 74% は、評価シードを変えた 3 回(74 / 70 / 70%、平均 71%)の最良値。同じコード経路で測ったベースは 46%(評価シード 5 つの平均は 43%)。1 回の学習の結果。

## 動画で見る手法の効果

指示文は全手法で共通(Task 0)。各 GIF は 4 倍速(元は約 52 秒)。GIF の下のリンクが元の動画。それぞれ 1 例で、改善の証拠は上の成功率の方を見る。

### 初期状態 14:ベース / RECAP / RL Token

| ベース(smolVLA) | RECAP | RL Token |
|:---:|:---:|:---:|
| <img src="docs/media/init14_base.gif" width="256" alt="ベース: 初期状態14で失敗"> | <img src="docs/media/init14_recap.gif" width="256" alt="RECAP: 初期状態14で成功"> | <img src="docs/media/init14_rlt.gif" width="256" alt="RL Token: 初期状態14で成功"> |
| ❌ **失敗**:1 つ目は運ぶが、2 つ目をカゴに入れられない | ✅ **成功**:2 つともカゴに入る | ✅ **成功**:2 つともカゴに入る |
| success_once 0.40 | success_once 0.50(条件プロンプトなし) | success_once 0.74 |
| [MP4](scripts/assets/video_init14_base.mp4) | [MP4](scripts/assets/video_init14_recap.mp4) | [MP4](scripts/assets/video_init14_rlt.mp4) |

### 初期状態 8:ベース / STEAM

| ベース(smolVLA) | STEAM |
|:---:|:---:|
| <img src="docs/media/init8_base.gif" width="256" alt="ベース: 初期状態8で失敗"> | <img src="docs/media/init8_steam.gif" width="256" alt="STEAM: 初期状態8で成功"> |
| ❌ **失敗**:缶がカゴの外のテーブルに残る | ✅ **成功**:缶がカゴの中に入る |
| success_once 0.40 | success_once 0.52(条件プロンプトなし) |
| [MP4](scripts/assets/video_init8_base.mp4) | [MP4](scripts/assets/video_init8_steam.mp4) |

## 手法の比較

### ひとことで言うと

- **RECAP**:「あとどれくらいで成功か」を予想するモデル(価値関数)を作り、成功に近づいた場面に「良い」の目印を付けて、VLA を学習し直す。
- **STEAM**:お手本の動画から「2 枚の画像が何ステップ離れているか」を当てるモデルを作り、前に進んだ場面に「良い」の目印を付けて、VLA を学習し直す。
- **RL Token**:VLA は変えずに、VLA の行動案を少し直す小さなネットワークを、シミュレータで試行錯誤させて学習する。

```
RECAP / STEAM(集めたデータだけで学習 = オフライン)
  ロールアウト収集 → 評価役のモデル(critic)を学習 → 各場面に良し悪し(advantage)を付ける → VLA を学習 → 評価

RL Token(シミュレータで動かしながら学習 = オンライン)
  ロールアウト収集 → VLA の内部情報を 1 本のベクトル(RL token)に圧縮 → 小さな actor-critic を強化学習 → 評価
```

### 比較表

| | RECAP | STEAM | RL Token |
|---|---|---|---|
| 強化学習が作用する場所 | 方策の学習目標(advantage 条件付き SFT) | 方策の学習目標(RECAP と同じ条件付き SFT) | 行動の洗練(凍結した VLA の出力を修正) |
| 更新するもの | VLA 全体 | VLA 全体 | 小さな actor-critic(actor は約 5 MB)。VLA は凍結 |
| critic | 価値関数(return を予測) | 時間オフセットの予測器(論文はアンサンブル。本実験は 1 つ) | Q 関数(行動の価値を予測) |
| 学習の形 | オフライン | オフライン | オンライン |
| 学習データ | 人のテレオペ、ロールアウト | 人のテレオペ、ロールアウト(critic の学習には失敗を使わない) | オンラインで集めるロールアウト(環境と報酬) |
| 報酬の設計 | 成否のみ(1 step −1、失敗 −300) | 不要(時間の順番が正解) | 必要(把持できたら +1) |
| 長所 | 方策勾配が不要で、flow matching の VLA に使える。テレオペ・ロールアウト・人の介入を同じ枠組みで使える | 報酬や手作りのラベルが不要。動作の遅さも advantage に現れる。アンサンブルで過大評価を抑える(論文) | 軽量で、学習が短い |
| 課題 | 学習が重い | 学習が重い | 報酬と、把持を判定する仕組み(シミュレータ用に調整)が必要 |
| 学習時間の合計(実測) | 約 45 時間 | 約 35 時間 | 約 14 時間 |
| 使った GPU | RTX 6000 Ada(48GB) | RTX A5000(24GB) | RTX A5000(24GB) |
| success_once(ベース 0.40) | 0.50 | 0.52 | **0.74** |

### 学習コストの内訳

| 手法 | 段階 | 学習ステップ数 | バッチ | 所要時間 | GPU |
|---|---|---|---:|---|---|
| RECAP | critic(価値モデル) | 4,000 step | 256 | 20.6 時間 | RTX 6000 Ada |
| RECAP | advantage 計算 | 62.3 万サンプル(推論) | — | 4.2 時間 | RTX 6000 Ada |
| RECAP | 方策(SFT) | 2,000 step | 256 | 20.3 時間 | RTX 6000 Ada |
| STEAM | critic | 2,000 step | 64 | 8.3 時間 | RTX A5000 |
| STEAM | advantage 計算 | 62.3 万サンプル(推論) | — | 約 9.8 時間 | RTX A5000 |
| STEAM | 方策(SFT) | 1,450 step | 256 | 16.5 時間 | RTX A5000 |
| RL Token | RL token の学習 | 6,000 step | 64 | 約 25 分 | RTX A5000 |
| RL Token | 1・2 つ目の把持の actor | 750 エポック | 512 | 約 8.2 時間 | RTX A5000 |
| RL Token | 2 つ目専用の actor | 400 エポック | 512 | 約 5.5 時間 | RTX A5000 |

ロールアウトの収集(約 20 時間)と、RL Token の特徴量の抽出(約 4 時間)は、上の時間に含まない。

## 実行手順

リポジトリのルートで、下のコマンドを順に実行する。手法は、共通の準備(手順 0・1)のあと、どれか 1 つだけでも実行できる。

```bash
git clone <このリポジトリの URL> libero_RL && cd libero_RL

bash scripts/repro/0_setup.sh      # 手順 0: 環境構築とモデルの取得
bash scripts/repro/1_data.sh       # 手順 1: ベースの評価と、ロールアウトの収集(共通)
bash scripts/repro/2_recap.sh      # RECAP:    学習 → 評価
bash scripts/repro/3_steam.sh      # STEAM:    学習 → 評価
bash scripts/repro/4_rltoken.sh    # RL Token: 学習 → 評価
```

> **このスクリプトの検証状況(重要)**: `scripts/repro/` は、実験で使ったコマンドと設定を、あとからまとめ直したもの。確認したのは、パッチが RLinf に適用できること、各コマンドの引数が実際の設定ファイルで読み込めること(GPU を使わない空実行)、一部のデータ処理までで、**GPU 上で最初から最後まで通して実行した確認はまだ**。途中で失敗した場合は、そのステップだけを直して再実行する。成功率も、上の表と一致するとは限らない([実験との違い](#実験との違い))。

### 必要なもの

| 項目 | 内容 |
|---|---|
| OS / GPU | Linux + NVIDIA GPU。RECAP は 48GB を推奨(24GB では micro batch を下げる)。STEAM、RL Token は 24GB |
| メモリ | 25GB 以上 |
| ディスク | 全手法で約 600GB(収集データ約 240GB、RL Token の特徴量約 100GB、checkpoint、モデル、仮想環境) |
| ツール | `git`、[`uv`](https://docs.astral.sh/uv/)、[`pixi`](https://pixi.sh) |
| システムのライブラリ | 描画に `libegl1`、`libopengl0`(例: `sudo apt-get install -y libegl1 libopengl0`) |
| Hugging Face | [`google/gemma-3-270m`](https://huggingface.co/google/gemma-3-270m) の利用規約に同意し、`pixi run hf auth login` |

どのスクリプトも、`bash scripts/repro/<名前>.sh <ステップ名>` で 1 ステップずつ実行できる(引数なしは全ステップ)。長時間かかるので、`tmux` や `nohup` の中で実行する。

```bash
nohup bash scripts/repro/2_recap.sh > recap.log 2>&1 &
```

### 手順 0: 環境構築とモデルの取得

```bash
bash scripts/repro/0_setup.sh
bash scripts/repro/0_setup.sh check   # 任意: GPU、描画、ライブラリの事前チェック
```

| ステップ | 内容 |
|---|---|
| `rlinf` | submodule の取得と、パッチの適用(`patches/apply_rlinf_patches.sh`) |
| `venvs` | `RLinf/.venv`(critic 用)、`RLinf/.venv-smolvla`(方策の学習・評価用)、pixi 環境(データ変換用) |
| `models` | smolVLA、SmolVLM2、SigLIP、Gemma の取得と、人のデモ(Task 0 の 3 本)の作成 |

### 手順 1: ベースの評価と、ロールアウトの収集(約 20 時間以上)

学習していない smolVLA を動かして、成功と失敗が混ざったデータ(ロールアウト)を集める。

```bash
bash scripts/repro/1_data.sh baseline   # ベースの成功率(目安 0.40)
bash scripts/repro/1_data.sh collect    # 収集: 評価用 1 回 + 学習用 12 回(1 回 約 360〜400 エピソード、1.5〜2 時間)
bash scripts/repro/1_data.sh convert    # LeRobot v2.1(動画)に変換して結合
```

| できるデータ(`data/smolvla_recap/`) | 中身 |
|---|---|
| `libero10_task0_sft_target3` | 人のテレオペ 3 本(836 フレーム) |
| `libero10_task0_train` | 学習用ロールアウト(実験では 4,122 本、成功 41%) |
| `libero10_task0_train_adv` | そのうち最初の 4 回分(約 1,460 本)。advantage を付けて方策の学習に使う |
| `libero10_task0_eval` | critic の確認用ロールアウト(64 本) |

収集の量は環境変数で変えられる(例: 動作確認なら `ROUNDS=1 ADV_ROUNDS=1 EPOCHS=5`)。収集が途中で落ちた場合は、`collected_v2/repro/<回>` を別の場所に移して、同じコマンドを再実行する。

### RECAP

```bash
bash scripts/repro/2_recap.sh           # 下の全ステップ
```

| ステップ | 内容 | 目安 |
|---|---|---|
| `returns` | 各フレームの return(1 step ごとに −1、失敗の終端に −300)を計算 | 短時間 |
| `critic` | 価値モデル(SigLIP2 + Gemma3-270M)を 4,000 step 学習 | 約 21 時間 |
| `advantage` | `A = 10 step 分の報酬 + V(10 step 先) − V(現在)` の上位 30% を positive にする(人のデモは全て positive) | 約 4 時間 |
| `v30` | 学習用データを LeRobot v3.0 に変換 | 短時間 |
| `train` | positive のフレームに `Advantage: positive` を付けて VLA を学習(1,000 step は人のデモ:ロールアウト = 50:50、続けて 1,000 step は全フレーム均等) | 約 20 時間 |
| `eval` | 条件プロンプトなし・ありの両方で評価 | 各 約 20 分 |

48GB より小さい GPU では `MB_CRITIC=4 MB_POLICY=8` のように下げる。

### STEAM

```bash
bash scripts/repro/3_steam.sh
```

| ステップ | 内容 | 目安 |
|---|---|---|
| `critic` | 成功したデータだけで、2 フレームの時間差(32 ステップ先まで、32 区分)を当てる critic を 2,000 step 学習 | 約 8 時間 |
| `advantage` | 各フレームと 32 step 先のペアを採点。ロールアウトの上位 30%、デモの上位 80% を positive。エピソード終端の偏りを補正(`steam_endfix.py`) | 約 10 時間 |
| `v30` | LeRobot v3.0 に変換(RECAP で作成済みなら飛ばす) | 短時間 |
| `train` | 条件付き SFT 1,000 step → positive のフレームだけで 450 step | 約 17 時間 |
| `eval` | 条件プロンプトなしで評価 | 約 20 分 |

`returns`(RECAP のステップ)は不要。

### RL Token

```bash
bash scripts/repro/4_rltoken.sh
```

| ステップ | 内容 | 目安 |
|---|---|---|
| `features` | 凍結した smolVLA に動画フレームを通し、画像トークン(128 × 960)を保存 | 約 4 時間、約 100GB |
| `token` | 小さな encoder-decoder で、トークンを 1 本のベクトル(RL token)に圧縮する学習(6,000 step) | 約 25 分 |
| `actor_d` | 1 つ目の把持を対象に actor-critic を学習(500 エポック) | 約 4 時間 |
| `actor_g` | 2 つ目の把持も対象にして、750 エポックまで追加学習 | 約 4 時間 |
| `actor_h` | 2 つ目の把持専用の actor を 400 エポック学習(1 つ目は `actor_g` の actor を固定) | 約 5.5 時間 |
| `eval_base` | actor を切って、同じコード経路でベースを評価 | 約 20 分 |
| `eval` | 最良の構成(H)を評価 | 約 20 分 |

把持(物を掴んで保持)している間かどうかは、グリッパの開き幅と指令から判定し、報酬は把持できたら +1。掴む場面だけ actor が行動し、それ以外は VLA の行動をそのまま実行する。学習が途中で落ちた場合は、同じステップを再実行すると、最後の checkpoint(50 エポックごと)から再開する。評価のシードは `EVAL_SEED=931000` のように変えられる。

### 結果の確認

- 成功率は、各 `eval` の最後に `eval/success_once` として表示される。
- ログは `outputs/logs/`、checkpoint は `RLinf/logs/`(RECAP、STEAM)と `outputs/rlt/`(RL Token)。
- 評価の動画は `RLinf/logs/<日時>-libero_10_smolvla*_eval/video/eval/`。

### 実験との違い

スクリプトは、1 台の GPU で順に実行できるようにまとめたため、実験そのものとは次の点が違う。

- 収集: 実験は 3 台で分担した。スクリプトは 1 台で 12 回に分けて集めるので、データの中身は一致しない。
- STEAM の critic: 実験は途中で再開しながら 2,000 step まで学習した。スクリプトは一度に学習する。
- RL Token: 実験で H の 1 つ目の把持に使った actor(G)の checkpoint は削除済みで、スクリプトは `actor_d` から学習し直す。そのため、74% が同じように出るとは限らない。
- 評価: 毎回、VLA のノイズが変わる(RECAP、STEAM)。同じモデルでも成功率は数 pt〜十数 pt ぶれる。
- 実験で使った wandb への記録は省いた(TensorBoard のみ)。

## うまくいかないとき

| 症状 | 対処 |
|---|---|
| GPU メモリ不足(OOM) | `MB_CRITIC` / `MB_POLICY`(micro batch)を下げる。RL Token は `TRAIN_ENVS=2` |
| Ray が `low on memory` で停止 | メモリを使う他の処理を止める。RL Token は `TRAIN_ENVS=2` |
| `eglQueryString` などの描画エラー | `libegl1`、`libopengl0` を入れる |
| LIBERO が入力待ちで落ちる(`EOFError`) | `~/.libero/config.yaml` が必要(`0_setup.sh venvs` が作る) |
| `Feature type 'List' not found` | v3.0 への変換は `scripts/convert_rlinf_to_lerobot_v30.sh`(`.venv-smolvla` 内で変換)を使う |
| モデルが見つからない(オフライン) | スクリプトは `HF_HUB_OFFLINE=1` で動く。`0_setup.sh models` を先に実行する |
| パッチを元に戻したい | `bash patches/apply_rlinf_patches.sh --revert` |

## ディレクトリ構成

| 場所 | 内容 |
|---|---|
| `scripts/repro/` | この README の実行手順のスクリプト |
| `patches/rlinf/` | RLinf への追加実装(smolVLA 対応、STEAM、RL Token など)。`RLinf/` は直接編集しない |
| `results/` | 各実験の詳しい結果と考察 |
| `docs/` | 論文の日本語訳、手順の詳細、作業記録 |
| `scripts/`(`repro/` 以外) | 実験で実際に使ったスクリプト(記録。パスは実験環境のもの) |

## 詳しい資料

| 内容 | 資料 |
|---|---|
| 発表スライド | [docs/RECAP_STEAM_RLToken.pptx](docs/RECAP_STEAM_RLToken.pptx) |
| RECAP の全実験 | [results/recap_smolvla_libero10_task0.md](results/recap_smolvla_libero10_task0.md) |
| STEAM の全実験 | [results/steam_smolvla_libero10_task0.md](results/steam_smolvla_libero10_task0.md) |
| RL Token の全実験 | [results/rlt_libero10_task0_experiments.md](results/rlt_libero10_task0_experiments.md) |
| π₀.₅ 版の RECAP の手順、各手順の補足 | [docs/reproduction_details.md](docs/reproduction_details.md) |
| 論文の日本語訳 | [RECAP(π*0.6)](docs/pi06_RECAP_ja.md) / [STEAM](docs/steam_paper_ja.md) / [RL Token](docs/rlt_online_rl_ja.md) |
