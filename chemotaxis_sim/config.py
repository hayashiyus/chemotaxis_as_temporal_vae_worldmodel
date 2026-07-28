"""全パラメータとシードの一元管理.

このモジュールはシミュレーション・学習・描画の全定数を保持する。
値はすべて「抽象的な無次元量」であり，特定の生物種や実験系を表すものではない
（本プロジェクトは教育・研究用の数理モデルであり，現実の細菌培養・操作・
改変・病原性・ウェットラボ手順とは無関係）。
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import List, Tuple


@dataclass
class FieldConfig:
    """2D栄養濃度場の設定."""

    L: float = 100.0            # 領域は [0, L]^2（無次元）
    grid: int = 300             # 濃度場を離散化する格子解像度
    # 各ガウス源: (中心x, 中心y, 振幅, 幅sigma)
    # 主源は広幅にして領域全体に使える勾配を張る（走化性が全域で機能するように）。
    sources: List[Tuple[float, float, float, float]] = dc_field(
        default_factory=lambda: [
            (70.0, 66.0, 1.00, 40.0),   # 主栄養源（広幅・領域全体の勾配）
            (34.0, 74.0, 0.42, 20.0),   # 副次源（別の局所極大）
            (58.0, 30.0, 0.30, 15.0),   # 弱い源（局所構造＝罠）
        ]
    )
    noise_amp: float = 0.04     # 平滑ノイズの振幅（場の質感）
    noise_smooth: float = 6.0   # ノイズの平滑化スケール（格子セル単位のガウス）


@dataclass
class AgentConfig:
    """run-and-tumble エージェントと適応コントローラの設定."""

    n_agents: int = 8           # 群れの個体数（run_and_tumble 動画用）
    focal: int = 0              # 潜在変数動画で追跡する個体のインデックス
    dt: float = 0.1             # 時間刻み（無次元）
    speed: float = 3.0          # run 中の一定速度
    rot_diffusion: float = 0.18 # run 中の回転拡散（rad, sqrt(dt) スケール）

    # --- 時間比較（fast/slow EMA）による勾配推定 ---
    sensor_noise: float = 0.010 # 濃度センサの雑音標準偏差（c は [0,1] 規格）
    tau_fast: float = 0.6       # 速い EMA の時定数
    tau_slow: float = 2.5       # 遅い EMA の時定数
    tau_gscale: float = 6.0     # g の規格化に使う RMS 追従の時定数

    # --- 適応 tumble レート則 λ = λ0 · exp(-β g) ---
    lambda0: float = 1.2        # 基準 tumble レート
    beta: float = 1.6           # 勾配感度（KL制御の指数形；§5.3 R*(Z) と同型）
    exp_clip: float = 4.0       # exp に渡す指数のクリップ（オーバーフロー回避）

    # 初期配置: 主栄養源から離れた低濃度側に散布
    init_center: Tuple[float, float] = (26.0, 26.0)
    init_spread: float = 7.0


@dataclass
class BeliefConfig:
    """2状態 Wonham 型ベイズ信念 Z_t の設定.

    状態: s ∈ {up(勾配上昇中), down(勾配下降中)}. Z_t = P(down | 観測履歴).
    観測は規格化知覚勾配 g（O(1)）。行動条件付き（R3）: 状態スイッチ率は
    自己の tumble レート λ に依存させる（tumble が方向相関を壊す）。
    """

    mu_g: float = 1.0           # 各状態下での g の期待値 ±mu_g
    sigma_g: float = 1.1        # g の観測尤度の標準偏差
    switch_base: float = 0.15   # 基準スイッチ率 w0（無情報化の下限）
    switch_gain: float = 0.10   # tumble レートへの結合係数 c_tumble
    clamp: float = 1e-4         # Z_t のクランプ [clamp, 1-clamp]
    kappa_star: float = 1.4     # 表示用 R*(Z)=λ0·exp(κ(Z-1/2)) の感度


@dataclass
class VAEConfig:
    """観測窓を符号化する小型 VAE（World Models の V に対応）."""

    patch: int = 16             # エゴセントリック観測窓の一辺（画素）
    patch_extent: float = 18.0  # 窓が世界座標で覆う半径（±extent）
    latent_dim: int = 8         # 潜在次元 z_t
    hidden: int = 128           # MLP 隠れ層幅
    n_train_patches: int = 6000 # 学習パッチ数（場全域・全ヘディングからサンプル）
    epochs: int = 40            # 学習エポック
    batch: int = 256
    lr: float = 1.5e-3
    beta_max: float = 0.3       # β-VAE の最終 KL 重み（posterior collapse 回避）
    kl_warmup: int = 15         # KL ウォームアップのエポック数
    use_torch: bool = True      # False で強制的に PCA フォールバック


@dataclass
class RenderConfig:
    """mp4 レンダリング設定."""

    steps: int = 620            # シミュレーション総ステップ（=動画フレーム数）
    fps: int = 25               # 620/25 ≈ 24.8 秒
    dpi: int = 100
    trail: int = 120            # 軌跡トレイルの表示長（ステップ）
    runtumble_figsize: Tuple[float, float] = (12.0, 6.4)
    latent_figsize: Tuple[float, float] = (12.0, 6.4)
    field_cmap: str = "YlGn"    # 栄養濃度（緑系；スクリーンショットの草地に対応）
    patch_cmap: str = "YlGn"
    codemap: str = "coolwarm"   # z_t ベクトルのヒートマップ帯


@dataclass
class Config:
    seed: int = 20240702
    outdir: str = "outputs"
    field: FieldConfig = dc_field(default_factory=FieldConfig)
    agent: AgentConfig = dc_field(default_factory=AgentConfig)
    belief: BeliefConfig = dc_field(default_factory=BeliefConfig)
    vae: VAEConfig = dc_field(default_factory=VAEConfig)
    render: RenderConfig = dc_field(default_factory=RenderConfig)


def default_config() -> Config:
    return Config()
