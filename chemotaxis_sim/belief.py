"""2状態 Wonham 型ベイズ信念フィルタ Z_t.

理論ノート §7 R2 の中心的同定に対応する「真の潜在＝信念（十分統計）」の実装:
VAE の連続潜在に対応するのは環境の離散真状態ではなく，観測を条件づけた
連続信念 Z_t ∈ [0,1] である（確率単体上の点）。

状態:  s ∈ {up (勾配上昇中／登坂), down (勾配下降中)}
信念:  Z_t = P(s_t = down | 観測履歴 g_{0:t})
観測:  規格化知覚勾配 g（O(1)）。尤度は各状態下で ±mu_g を平均とするガウス。
遷移:  離散時間の2状態マルコフ。スイッチ率は自己の tumble レート λ に依存
        （§5.2 / R3: 行動条件付き世界モデル — tumble が方向相関を壊す）。

更新は「予測（遷移事前）→ 補正（尤度）」のベイズ濾波であり，
これは §4.3 の φ_{s_t}=σ(ln P(o|s)+ln P(s|s',u')) と同じ構造をもつ。
コントローラ（agent.py）とは分離して並走させる（Z_t は理論アンカー兼可視化用）。
"""

from __future__ import annotations

import math

from .config import BeliefConfig


class BeliefFilter:
    """1個体分の逐次ベイズ信念フィルタ（スカラー Z_t）."""

    def __init__(self, cfg: BeliefConfig):
        self.cfg = cfg
        self.Z = 0.5          # 初期は無情報
        self._inv_2s2 = 1.0 / (2.0 * cfg.sigma_g ** 2)

    def _clamp(self, z: float) -> float:
        lo, hi = self.cfg.clamp, 1.0 - self.cfg.clamp
        return min(hi, max(lo, z))

    def update(self, g: float, tumble_rate: float, dt: float) -> float:
        """規格化知覚勾配 g と現 tumble レートから Z_t を1ステップ更新.

        Parameters
        ----------
        g : 規格化知覚勾配（登坂で正，下降で負）
        tumble_rate : 現在の λ（行動条件付き遷移に用いる）
        dt : 時間刻み
        """
        cfg = self.cfg

        # --- 予測（遷移事前）: 行動条件付きスイッチ率 ---
        w = cfg.switch_base + cfg.switch_gain * tumble_rate  # 単位時間あたり
        p_switch = min(0.49, w * dt)
        Zp = self.Z * (1.0 - p_switch) + (1.0 - self.Z) * p_switch

        # --- 補正（尤度 × 事前）: g のガウス尤度 ---
        # down なら g≈-mu_g, up なら g≈+mu_g を期待
        ll_down = -((g + cfg.mu_g) ** 2) * self._inv_2s2
        ll_up = -((g - cfg.mu_g) ** 2) * self._inv_2s2
        # 数値安定化のため最大値を引いてから exp
        m = max(ll_down, ll_up)
        ld = math.exp(ll_down - m)
        lu = math.exp(ll_up - m)
        num = Zp * ld
        den = num + (1.0 - Zp) * lu + 1e-300
        self.Z = self._clamp(num / den)
        return self.Z

    def optimal_rate(self, lambda0: float) -> float:
        """表示用の信念由来「最適」tumble レート R*(Z)=λ0·exp(κ(Z-1/2)).

        §5.3 の R*(Z_t)=R_0·exp(-β(Z_t-1/2)dV/dZ) の教育的簡略形。
        Z（下降信念）が高いほど tumble を増やす，という単調方策を表す。
        """
        expo = self.cfg.kappa_star * (self.Z - 0.5)
        expo = max(-6.0, min(6.0, expo))
        return lambda0 * math.exp(expo)
