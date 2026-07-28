"""2D栄養濃度場（抽象モデル）.

濃度場 c(x,y) は複数の2Dガウス隆起の和に弱い平滑ノイズを重ねたもの。
任意座標の濃度・勾配を双線形補間で与え，エージェントのヘディングに整列した
局所窓（エゴセントリック観測パッチ）を回転サンプリングで抽出する。

理論ノートとの対応:
  - c(x,y)             … 環境の潜在的な「餌」ランドスケープ（[P3] の [L]_t の源）
  - 局所濃度 c(p_t)    … 観測 o_t=Y_t の素（§5.1: Y_t=h([L]_t)+√σ W_t）
  - エゴセントリック窓 … World Models の V（Vision）への画像入力に対応
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .config import FieldConfig


class ConcentrationField:
    """離散格子上の濃度場と，連続座標に対する補間アクセサ."""

    def __init__(self, cfg: FieldConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.L = cfg.L
        self.G = cfg.grid

        # 格子座標（世界単位）
        xs = np.linspace(0.0, cfg.L, cfg.grid)
        ys = np.linspace(0.0, cfg.L, cfg.grid)
        gx, gy = np.meshgrid(xs, ys)  # shape (G, G), gy が行方向

        # ガウス源の和
        c = np.zeros_like(gx)
        for (cx, cy, amp, sig) in cfg.sources:
            c += amp * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2.0 * sig ** 2))

        # 弱い平滑ノイズ（場の質感；決定論的にシード）
        if cfg.noise_amp > 0.0:
            raw = rng.standard_normal((cfg.grid, cfg.grid))
            smooth = gaussian_filter(raw, sigma=cfg.noise_smooth)
            smooth /= (smooth.std() + 1e-12)
            c = c + cfg.noise_amp * smooth

        # [0,1] に規格化
        c -= c.min()
        c /= (c.max() + 1e-12)
        self.C = c.astype(np.float64)  # shape (G, G), 添字 [row=y, col=x]

        # 勾配（世界単位あたり）。np.gradient(A, d) は軸0(row=y), 軸1(col=x) の順で返す
        spacing = cfg.L / (cfg.grid - 1)
        gy_arr, gx_arr = np.gradient(self.C, spacing)
        self.dCdy = gy_arr  # 軸0 = 行 = y
        self.dCdx = gx_arr  # 軸1 = 列 = x

    # ---- 座標変換 ----
    def _to_index(self, x, y):
        """世界座標 (x,y) を格子添字 (row=iy, col=ix) に変換."""
        ix = np.asarray(x) / self.L * (self.G - 1)
        iy = np.asarray(y) / self.L * (self.G - 1)
        return iy, ix

    # ---- 補間アクセサ ----
    def concentration(self, x, y) -> np.ndarray:
        """(x,y) における濃度（双線形補間，境界外はクランプ）."""
        iy, ix = self._to_index(x, y)
        coords = np.vstack([np.ravel(iy), np.ravel(ix)])
        val = map_coordinates(self.C, coords, order=1, mode="nearest")
        return val.reshape(np.shape(x))

    def gradient(self, x, y):
        """(x,y) における濃度勾配 (dc/dx, dc/dy)."""
        iy, ix = self._to_index(x, y)
        coords = np.vstack([np.ravel(iy), np.ravel(ix)])
        gx = map_coordinates(self.dCdx, coords, order=1, mode="nearest")
        gy = map_coordinates(self.dCdy, coords, order=1, mode="nearest")
        return gx.reshape(np.shape(x)), gy.reshape(np.shape(x))

    # ---- エゴセントリック観測窓 ----
    def egocentric_patch(self, pos, theta, extent: float, W: int) -> np.ndarray:
        """エージェント中心・ヘディング整列の局所濃度窓を返す (W×W).

        画像は「進行方向が上」を向くように回転する（World Models のフレームと
        同じく，自己中心的な見え方を与える）。境界外は最近傍でクランプ。
        """
        # 局所座標グリッド: lx=右方向, ly=前方向 in [-extent, extent]
        lin = np.linspace(-extent, extent, W)
        lx, ly = np.meshgrid(lin, lin)
        # 画像は上が前方になるよう ly を上向き（行0が前方）に
        ly = ly[::-1, :]

        # ヘディング theta を「前方」とする回転。前方単位ベクトル f=(cosθ,sinθ),
        # 右方向単位ベクトル r=(sinθ,-cosθ)。世界点 = pos + lx*r + ly*f
        ct, st = np.cos(theta), np.sin(theta)
        wx = pos[0] + lx * st + ly * ct
        wy = pos[1] - lx * ct + ly * st

        iy, ix = self._to_index(wx, wy)
        coords = np.vstack([iy.ravel(), ix.ravel()])
        patch = map_coordinates(self.C, coords, order=1, mode="nearest")
        return patch.reshape(W, W)
