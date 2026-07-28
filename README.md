# chemotaxis_as_temporal_vae_worldmodel

run-and-tumble 走化性を、**時系列 VAE・行動条件付き世界モデル・適応コントローラ**
という観点から解釈し、2 次元の抽象シミュレーションとして可視化する教育・研究用
Python プロジェクトです。

この実装では、複数の栄養源を持つ濃度場の中を bacteria-like agent 群が移動します。
各個体は現在値だけでなく、速い／遅い指数移動平均によって濃度の時間変化を推定し、
登坂中は run を延長し、下降中は tumble を増やします。同時に、

- 解析的な 2 状態ベイズ信念 \(Z_t=P(\text{下降中}\mid\text{観測履歴})\)
- 観測画像を圧縮する 8 次元の VAE 潜在 \(z_t\)

を計算し、同じ軌跡から 2 本の MP4 を生成します。

> **モデルの範囲**
>
> 本プロジェクトは無次元の 2D 点粒子を用いた抽象的な数理モデルです。特定の生物種、
> 細菌培養、遺伝子操作、病原性、増殖、ウェットラボ手順を扱うものではありません。
> 描画上の桿菌形状と鞭毛も、運動状態を読みやすくするための模式表現です。

## 生成済みデモ

リポジトリには、既定設定で生成した動画を同梱しています。

| 動画 | 内容 | 仕様 |
|---|---|---|
| [`outputs/run_and_tumble.mp4`](outputs/run_and_tumble.mp4) | 濃度場上の群れ、focal 個体の軌跡、知覚勾配、tumble レート、群れ平均濃度 | H.264、1200×640、25 fps、620 frames、24.8 秒 |
| [`outputs/observation_vs_latent.mp4`](outputs/observation_vs_latent.mp4) | 実観測と VAE 再構成、8 次元潜在、2D 射影、解析的信念 \(Z_t\) の比較 | H.264、1200×640、25 fps、620 frames、24.8 秒 |

GitHub の画面で動画がインライン再生されない場合は、リンク先の Download ボタンから
取得してください。

## クイックスタート

### 1. リポジトリを取得

```bash
git clone https://github.com/hayashiyus/chemotaxis_as_temporal_vae_worldmodel.git
cd chemotaxis_as_temporal_vae_worldmodel
```

### 2. Python 仮想環境と依存パッケージを準備

Python 3.9 以上を想定しています。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Windows PowerShell では、仮想環境の有効化に次を使います。

```powershell
.venv\Scripts\Activate.ps1
```

PyTorch は任意です。インストールされていれば小型 β-VAE を学習し、なければ同じ
インターフェースを持つ SVD-PCA モデルへ自動的にフォールバックします。PyTorch 版を
使う場合は、利用環境に合う方法で追加インストールしてください。

```bash
python3 -m pip install torch
```

### 3. FFmpeg を準備

動画出力には、`PATH` 上から実行できる FFmpeg が必要です。

```bash
ffmpeg -version
```

見つからない場合は、macOS では `brew install ffmpeg`、Debian/Ubuntu 系では
`sudo apt install ffmpeg` など、OS に合う方法で導入してください。

### 4. まず短縮版を実行

```bash
python3 -m chemotaxis_sim.run_all --quick
```

VAE 学習、群れシミュレーション、数値検証、動画レンダリングが順に実行され、
`outputs/` に 2 本の MP4 が作られます。

## 実行コマンド

| コマンド | 用途 |
|---|---|
| `python3 -m chemotaxis_sim.run_all` | 既定のフル実行。6000 学習パッチ、40 epochs、620 frames |
| `python3 -m chemotaxis_sim.run_all --quick` | 動作確認用。2000 学習パッチ、15 epochs、160 frames |
| `python3 -m chemotaxis_sim.run_all --no-torch` | PyTorch を使わず、PCA 潜在モデルを強制 |
| `python3 -m chemotaxis_sim.run_all --quick --no-torch` | 最も軽い確認方法 |
| `python3 -m chemotaxis_sim.run_all --outdir result` | 動画の保存先を `result/` に変更 |
| `python3 chemotaxis_sim/run_all.py --quick` | モジュール形式を使わない直接実行 |

既定値での処理量は CPU 性能、PyTorch の有無、FFmpeg の設定によって変わります。
`--quick --no-torch` は依存関係と描画経路を素早く確認したい場合に適しています。

## 全体の処理フローとファイル関係図

```mermaid
flowchart TD
    CLI["run_all.py<br/>CLI・検証・全体実行"] --> CFG["config.py<br/>全設定と乱数 seed"]
    CLI --> ORCH["simulate.py<br/>学習とシミュレーションの統合"]
    CFG --> FIELD["field.py<br/>2D 濃度場・局所観測"]
    ORCH --> FIELD
    FIELD --> PATCH["学習用エゴセントリック<br/>観測パッチ"]
    PATCH --> VAE["vae.py<br/>β-VAE または PCA"]
    ORCH --> AGENT["agent.py<br/>run-and-tumble 群れ"]
    AGENT --> FIELD
    AGENT --> BELIEF["belief.py<br/>逐次ベイズ信念 Z_t"]
    AGENT --> HIST["共通の軌跡・観測履歴 hist"]
    VAE --> FOCAL["focal 個体の z_t・再構成・2D 射影"]
    HIST --> FOCAL
    HIST --> R1["render_runtumble.py"]
    FOCAL --> R2["render_latent.py"]
    STYLE["_style.py<br/>日本語フォント設定"] --> R1
    STYLE --> R2
    BAC["bacterium.py<br/>胴体・鞭毛アーティスト"] --> R1
    BAC --> R2
    R1 --> MP4A["run_and_tumble.mp4"]
    R2 --> MP4B["observation_vs_latent.mp4"]
```

重要なのは、**群れの軌跡を一度だけ生成し、両方の動画が同じ `hist` を使う**ことです。
したがって、2 本の動画で位置、tumble イベント、濃度、信念の時系列が食い違いません。

## モデルの中身

### 1. 2D 濃度場

`field.py` の `ConcentrationField` は、複数の 2D ガウス源と平滑ノイズを合成し、
濃度 \(c(x,y)\) を \([0,1]\) に規格化します。連続座標に対しては双線形補間で濃度と
勾配を返します。

VAE への画像入力には、個体の位置と向きを基準に回転サンプリングした
`W × W` のエゴセントリック局所窓を使います。画像では進行方向が常に上になるため、
位置だけでなく「現在どちらへ向いているか」に依存した観測になります。

### 2. run-and-tumble と適応コントローラ

各個体の雑音付きセンサ値を

\[
Y_t=c(p_t)+\eta_t
\]

とし、速い EMA と遅い EMA の差から知覚勾配を求めます。

\[
\begin{aligned}
\mathrm{EMA}_{fast} &\leftarrow \mathrm{EMA}_{fast}
  + \frac{\Delta t}{\tau_{fast}}(Y_t-\mathrm{EMA}_{fast}) \\
\mathrm{EMA}_{slow} &\leftarrow \mathrm{EMA}_{slow}
  + \frac{\Delta t}{\tau_{slow}}(Y_t-\mathrm{EMA}_{slow}) \\
g_{raw} &= \mathrm{EMA}_{fast}-\mathrm{EMA}_{slow}
\end{aligned}
\]

`g_raw` は追従 RMS で規格化され、適応 tumble レート

\[
\lambda_t=\lambda_0\exp(-\beta g_t)
\]

に変換されます。1 ステップ中に tumble する確率は

\[
P(\mathrm{tumble})=1-\exp(-\lambda_t\Delta t)
\]

です。したがって \(g_t>0\) の登坂中は \(\lambda_t\) が下がって run が長くなり、
\(g_t<0\) の下降中は再配向が増えます。run 中は一定速度の前進と微小回転拡散、
tumble 時は一様ランダムな方向への再配向を行い、領域端では反射します。

### 3. 行動条件付きベイズ信念

`belief.py` は

\[
Z_t=P(\mathrm{下降中}\mid g_{0:t})
\]

を保持する 2 状態 Wonham 型フィルタの離散版です。更新は次の 2 段階です。

1. **予測**：状態スイッチ率
   \(w=w_0+c_{\mathrm{tumble}}\lambda_t\) を用いて事前を更新する。
2. **補正**：登坂／下降状態ごとのガウス尤度と事前を掛け、正規化する。

予測のスイッチ率が自分の tumble レート \(\lambda_t\) に依存するため、これは
「自分の行動が次の潜在状態予測を変える」という行動条件付き世界モデルになっています。

この \(Z_t\) はコントローラへの直接入力ではなく、理論上の十分統計を示すために
並走させています。実際の行動制御は `agent.py` の \(g_t\) によって行われます。

### 4. 学習潜在 \(z_t\)

`vae.py` は同じ API を持つ 2 種類の潜在モデルを提供します。

- `TorchVAE`：16×16 観測窓を 8 次元へ圧縮する MLP β-VAE。KL ウォームアップを使う。
- `PCALatentModel`：SVD による線形圧縮。PyTorch がない場合、学習が失敗した場合、
  または `--no-torch` 指定時に使う。

学習後、focal 個体の各観測を `encode` し、`decode` で再構成します。さらに固定 PCA
射影で \(z_t\) を 2D 表示します。

解析的信念 \(Z_t\) と VAE 潜在 \(z_t\) は**独立に計算される別の量**です。前者は
観測履歴を条件とする逐次信念、後者は各時刻の局所画像を圧縮した学習表現です。
両者の連動は、同じ環境・観測系列に駆動されることによる構造的対応を可視化するもので、
数学的同一性を主張するものではありません。

## ファイルごとの機能

### 実行コード

| ファイル | 主な公開要素 | 機能と依存関係 |
|---|---|---|
| `chemotaxis_sim/__init__.py` | `Config`, `default_config` | パッケージ入口。設定 API を再公開する |
| `chemotaxis_sim/config.py` | `FieldConfig`, `AgentConfig`, `BeliefConfig`, `VAEConfig`, `RenderConfig`, `Config`, `default_config()` | 濃度場、個体、信念、VAE、描画、乱数 seed の全既定値を一元管理する |
| `chemotaxis_sim/field.py` | `ConcentrationField` | ガウス源＋平滑ノイズの場を構築し、濃度、勾配、向き付き局所観測窓を補間する |
| `chemotaxis_sim/belief.py` | `BeliefFilter` | 1 個体分の \(Z_t\) を「遷移予測→尤度補正」で更新する。表示用 `optimal_rate()` も持つ |
| `chemotaxis_sim/agent.py` | `Swarm`, `simulate()` | N 個体のセンサ、EMA、tumble 判定、移動、境界反射、信念更新を行い、全履歴を配列化する |
| `chemotaxis_sim/vae.py` | `TorchVAE`, `PCALatentModel`, `build_latent_model()` | 観測窓の学習、符号化、復号、固定 2D 射影を提供し、必要時に PCA へフォールバックする |
| `chemotaxis_sim/simulate.py` | `sample_training_patches()`, `run_simulation()` | 濃度場構築、学習データ作成、潜在モデル学習、群れ実行、focal 個体の後処理を統合する |
| `chemotaxis_sim/bacterium.py` | `Bacterium`, `tumble_envelope()`, `make_bacterium()` | matplotlib 上の桿菌状胴体と鞭毛を生成する。run 時は束、tumble 時は分離する視覚効果を付ける |
| `chemotaxis_sim/_style.py` | `setup_fonts()` | 利用可能な CJK フォントを選び、日本語ラベルと負号の描画を整える |
| `chemotaxis_sim/render_runtumble.py` | `render()` | 濃度場、全個体、軌跡、\(g_t\)、\(\lambda_t\)、平均濃度を 1 本目の MP4 に描画する |
| `chemotaxis_sim/render_latent.py` | `render()` | 実観測、全体位置、VAE 再構成、潜在ベクトル、2D 射影、\(Z_t\) を 2 本目の MP4 に描画する |
| `chemotaxis_sim/run_all.py` | `verify()`, `main()` | CLI。全処理を起動し、net climb・信念範囲・潜在モデル損失を検証して 2 本の動画を保存する |

### 文書・出力・環境

| ファイル | 内容 |
|---|---|
| `README.md` | セットアップ、実行、アーキテクチャ、全ファイルの役割、制約をまとめた本書 |
| `THEORY_NOTES.md` | この実装が World Models、能動的推論、確率最適制御とどう対応するかを整理した実装寄りの理論ノート |
| `chemotaxis_as_temporal_vae_worldmodel.md` | 3 系統の理論を時系列 VAE の観点から比較する詳細な原ノート |
| `requirements.txt` | 実行に必須の Python パッケージ。PyTorch と FFmpeg は別途任意／外部依存 |
| `.gitignore` | Python キャッシュ、仮想環境、OS・エディタ由来ファイルを Git 管理から除外 |
| `outputs/run_and_tumble.mp4` | 既定設定で生成済みの群れ動画 |
| `outputs/observation_vs_latent.mp4` | 既定設定で生成済みの観測／潜在比較動画 |

## 主要なデータ構造

`run_simulation(cfg)` はレンダラー間で共有する辞書を返します。

```text
sim
├── cfg                 Config
├── field               ConcentrationField
├── model               TorchVAE または PCALatentModel
├── model_kind          "torch-vae" または "pca"
├── train_patches       (n_train_patches, W, W)
├── hist
│   ├── pos             (T, N, 2)
│   ├── theta           (T, N)
│   ├── g               (T, N)
│   ├── lam             (T, N)
│   ├── Z               (T, N)
│   ├── c               (T, N)
│   ├── tumble          (T, N), bool
│   └── p_tumble        (T, N)
└── focal
    ├── index           追跡個体番号
    ├── patch           (T, W, W)
    ├── recon           (T, W, W)
    ├── z               (T, latent_dim)
    ├── z2d             (T, 2)
    ├── Z, g, lam, c    各 (T,)
```

既定値は \(T=620\)、\(N=8\)、\(W=16\)、`latent_dim=8` です。

## 設定の変更

すべての既定値は `chemotaxis_sim/config.py` の dataclass にあります。CLI にない設定を
一時的に変更したい場合は、次のように Python から実行できます。

```python
from pathlib import Path

from chemotaxis_sim.config import default_config
from chemotaxis_sim.render_latent import render as render_latent
from chemotaxis_sim.render_runtumble import render as render_runtumble
from chemotaxis_sim.run_all import verify
from chemotaxis_sim.simulate import run_simulation

cfg = default_config()
cfg.seed = 1234
cfg.agent.n_agents = 12
cfg.agent.beta = 2.0
cfg.render.steps = 300
cfg.vae.use_torch = False
cfg.outdir = "custom_outputs"

outdir = Path(cfg.outdir)
outdir.mkdir(parents=True, exist_ok=True)

sim = run_simulation(cfg)
verify(sim)
render_runtumble(sim, str(outdir / "run_and_tumble.mp4"))
render_latent(sim, str(outdir / "observation_vs_latent.mp4"))
```

変更頻度の高い設定は次のとおりです。

| 設定 | 既定値 | 意味 |
|---|---:|---|
| `seed` | `20240702` | NumPy と PyTorch に渡す乱数 seed |
| `field.L` / `field.grid` | `100.0` / `300` | 正方領域の大きさ／内部格子解像度 |
| `field.sources` | 3 個 | `(x, y, amplitude, sigma)` 形式のガウス源 |
| `agent.n_agents` | `8` | 群れの個体数 |
| `agent.dt` / `agent.speed` | `0.1` / `3.0` | 時間刻み／run 速度 |
| `agent.lambda0` / `agent.beta` | `1.2` / `1.6` | 基準 tumble レート／勾配感度 |
| `agent.sensor_noise` | `0.010` | 濃度センサ雑音の標準偏差 |
| `vae.patch` / `vae.latent_dim` | `16` / `8` | 観測窓サイズ／潜在次元 |
| `vae.n_train_patches` / `vae.epochs` | `6000` / `40` | VAE 学習データ数／反復回数 |
| `render.steps` / `render.fps` | `620` / `25` | シミュレーション・動画フレーム数／fps |
| `render.trail` | `120` | 画面に残す軌跡の長さ |

## 動画の読み方

### `run_and_tumble.mp4`

- 左：栄養濃度場、ガウス源、全個体、各個体の軌跡。
- 赤い大きな個体：`agent.focal` で指定した追跡対象。
- 鞭毛が束になった状態：run。
- 鞭毛が広がる状態：tumble イベント後の短い可視化エンベロープ。
- 右上：focal 個体の規格化知覚勾配 \(g_t\)。
- 右中：適応 tumble レート \(\lambda_t\)。
- 右下：群れ平均濃度。序盤より終盤が高ければ net climb の一つの指標になる。

### `observation_vs_latent.mp4`

- 左上：進行方向を上にそろえた実際の局所観測 \(o_t\)。
- 左下：focal 個体の世界座標上の位置・向き・軌跡。
- 右上：`decode(z_t)` による再構成。圧縮で失われる細部も確認できる。
- 右中：8 次元潜在 \(z_t\) の各成分。
- 右下左：全時系列を基準に固定した 2D PCA 射影。
- 右下右：解析的信念 \(Z_t\)。0 側が登坂、1 側が下降の信念を表す。

## 実行時の検証

`run_all.py` の `verify()` はレンダリング前に次を表示します。

1. 群れ平均濃度の序盤 10% と終盤 10% の差。既定の判定では `+0.02` より大きいと
   net climb が正とみなす。
2. 全個体・全時刻の \(Z_t\) が有限かつ \([0,1]\) 内にあるか。
3. VAE または PCA の最終学習損失が有限か。

これは回帰テストではなく、1 回の確率シミュレーションに対する簡易な健全性確認です。
パラメータや seed を大きく変えた場合、net climb 警告はコード故障ではなく、選んだ条件で
走化性バイアスが弱かったことを意味する場合があります。

## 再現性

- 既定 seed は `20240702` で、濃度場、学習パッチ、初期配置、センサ雑音、tumble 判定に
  同じ NumPy Generator を使います。
- PyTorch 使用時は `torch.manual_seed(seed)` も設定します。
- 同じ seed でも Python、NumPy、SciPy、PyTorch、BLAS、FFmpeg の版やプラットフォームが
  異なると、学習値や動画バイト列が完全一致しないことがあります。
- 比較実験では、`model_kind`、依存パッケージ版、設定値、seed を一緒に記録してください。

## よくある問題

### `Requested MovieWriter (ffmpeg) not available`

FFmpeg 実行ファイルが未導入、または `PATH` にありません。まず
`ffmpeg -version` が成功することを確認してください。

### 日本語が `□` で表示される

`_style.py` は macOS、Windows、Linux でよく使われる CJK フォントを順に探索します。
候補がない環境では日本語対応フォントを追加し、matplotlib のフォントキャッシュを
更新してください。計算結果自体には影響しません。

### PyTorch の学習が失敗し、PCA に切り替わる

これは設計されたフォールバックです。ログの `モデル種別: pca` で確認できます。
VAE を必須にしたい場合は PyTorch 環境を確認し、`--no-torch` を外して再実行してください。

### 実行時間やメモリを減らしたい

まず `--quick --no-torch` を使ってください。さらに減らす場合は
`render.steps`、`vae.n_train_patches`、`vae.epochs`、`field.grid`、
`agent.n_agents` を小さくします。

## 理論文書

- [`THEORY_NOTES.md`](THEORY_NOTES.md)：実装と数理要素の対応、仮定、限界、拡張案。
- [`chemotaxis_as_temporal_vae_worldmodel.md`](chemotaxis_as_temporal_vae_worldmodel.md)：
  World Models、能動的推論、確率最適制御の対応を式とともに検討した詳細ノート。

特に、「数学的同一性」「構造的同型」「類比」を区別すること、および解析的信念
\(Z_t\) と学習潜在 \(z_t\) を同一視しないことが、このプロジェクトの重要な前提です。
