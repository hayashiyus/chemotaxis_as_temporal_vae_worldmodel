"""鞭毛を持つ bacteria-like agent の写実的描画（matplotlib アーティスト）.

点ノードではなく，桿菌状の胴体（capsule）＋複数の鞭毛（flagella）として描く。
- run（遊泳）中: 鞭毛が束（bundle）になり同期的に波打つ → 直進推進
- tumble 中: 鞭毛がほどけて（separated）四方に広がり位相もばらける → 再配向
鞭毛は時間 t に対する進行波として常に揺らぐ（swim に併せて undulate）。

参考: E. coli の run（鞭毛束・反時計回り）／tumble（鞭毛分離・時計回り）の模式図。
本描画は抽象的・教育的な可視化であり，実際の細菌の形態・鞭毛数・運動の厳密な
再現ではない（点粒子モデルの見た目を生物らしくするための様式化）。
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Polygon


def _capsule_local(length: float, width: float, n: int = 20) -> np.ndarray:
    """ローカル座標（x=前方, y=左）での桿菌（stadium）輪郭点を返す."""
    r = 0.5 * width
    h = max(0.5 * length - r, 1e-6)          # 直線部の半長
    a1 = np.linspace(-np.pi / 2, np.pi / 2, n)     # 前方キャップ
    front = np.column_stack([h + r * np.cos(a1), r * np.sin(a1)])
    a2 = np.linspace(np.pi / 2, 3 * np.pi / 2, n)  # 後方キャップ
    rear = np.column_stack([-h + r * np.cos(a2), r * np.sin(a2)])
    return np.vstack([front, rear])


def tumble_envelope(tumble_bool: np.ndarray, dt: float, tau: float = 0.45) -> np.ndarray:
    """tumble イベント (T,N) bool → 減衰する tumble 強度 (T,N) float in [0,1].

    tumble が起きたフレームで 1 に跳ね上がり，時定数 tau で 0 へ減衰する。
    これにより鞭毛の「ほどけ」が数フレームにわたり視認できる。
    """
    T, N = tumble_bool.shape
    out = np.zeros((T, N))
    decay = float(np.exp(-dt / tau))
    val = np.zeros(N)
    for t in range(T):
        val = val * decay
        val[tumble_bool[t]] = 1.0
        out[t] = val
    return out


class Bacterium:
    """1個体の写実的描画（胴体 Polygon ＋ 複数鞭毛 Line2D）.

    アーティストは一度だけ生成し，`update()` で頂点・曲線を差し替える
    （mp4 レンダリングでの再生成を避ける）。
    """

    def __init__(self, ax, *, n_flagella=4, body_len=3.4, body_wid=1.35,
                 flag_len=5.4, body_color="#a93226", edge_color="#5e1a12",
                 flag_color="#cd6155", flag_lw=1.0, zorder=6,
                 wave_cycles=1.7, wave_speed=9.0, body_alpha=1.0):
        self.n = n_flagella
        self.body_len = body_len
        self.body_wid = body_wid
        self.flag_len = flag_len
        self.k = 2 * np.pi * wave_cycles / flag_len      # 空間波数
        self.wave_speed = wave_speed                     # 進行波の速さ（位相/時間）
        self._local = _capsule_local(body_len, body_wid)

        # 鞭毛ごとの基準パターン（-1..1 に対称配置）
        self._pat = np.array([0.0]) if n_flagella == 1 else np.linspace(-1.0, 1.0, n_flagella)
        self._yoff = self._pat * 0.16 * body_wid         # 基部の横ずれ（束の厚み）
        self._decoh = self._pat * 2.3                    # tumble 時の位相ばらけ

        # 鞭毛動態パラメータ（run: 束/低振幅, tumble: 分離/高振幅）
        self.run_spread = 0.10
        self.tumble_spread = 0.85
        self.amp_run = 0.34 * body_wid
        self.amp_tumble = 0.62 * body_wid
        self._s = np.linspace(0.0, flag_len, 26)
        self._env = (self._s / flag_len) ** 0.85         # 先端ほど大きい振幅包絡

        # アーティスト（鞭毛は胴体の下に描く）
        self.flagella = []
        for _ in range(n_flagella):
            (ln,) = ax.plot([], [], "-", color=flag_color, lw=flag_lw,
                            solid_capstyle="round", alpha=0.9, zorder=zorder - 1)
            self.flagella.append(ln)
        self.body = Polygon(self._local, closed=True, facecolor=body_color,
                            edgecolor=edge_color, lw=0.9, zorder=zorder,
                            alpha=body_alpha, joinstyle="round")
        ax.add_patch(self.body)

    @property
    def artists(self):
        return [self.body, *self.flagella]

    def update(self, pos, theta, t, tumble=0.0):
        """位置 pos, ヘディング theta, 時間 t, tumble 強度∈[0,1] で描画更新."""
        c, s = np.cos(theta), np.sin(theta)

        # 胴体（ローカル → ワールド回転平行移動）
        lx, ly = self._local[:, 0], self._local[:, 1]
        bx = lx * c - ly * s + pos[0]
        by = lx * s + ly * c + pos[1]
        self.body.set_xy(np.column_stack([bx, by]))

        # 鞭毛: 後端（ローカル x=-body_len/2）から後方へ扇状に伸びる進行波
        base_lx = -0.5 * self.body_len
        spread = self.run_spread + tumble * (self.tumble_spread - self.run_spread)
        amp = self.amp_run + tumble * (self.amp_tumble - self.amp_run)
        phase0 = self.wave_speed * t
        sv, env = self._s, self._env
        for j, ln in enumerate(self.flagella):
            alpha_j = self._pat[j] * spread
            phi = np.pi + alpha_j                 # 後方 + 開き角（ローカル）
            uc, us = np.cos(phi), np.sin(phi)      # 鞭毛軸
            vc, vs = -np.sin(phi), np.cos(phi)     # 直交（波の向き）
            phase = phase0 + tumble * self._decoh[j]
            w = amp * env * np.sin(self.k * sv - phase)
            fx = base_lx + sv * uc + w * vc
            fy = self._yoff[j] + sv * us + w * vs
            wx = fx * c - fy * s + pos[0]
            wy = fx * s + fy * c + pos[1]
            ln.set_data(wx, wy)


def make_bacterium(ax, *, focal=False, scale=1.0, zorder=6, wave_speed=9.0):
    """用途別の色・寸法を備えた Bacterium を生成するファクトリ."""
    if focal:
        return Bacterium(
            ax, n_flagella=5, body_len=4.6 * scale, body_wid=1.7 * scale,
            flag_len=7.2 * scale, body_color="#e74c3c", edge_color="#7b241c",
            flag_color="#e67e22", flag_lw=1.4, zorder=zorder, wave_speed=wave_speed,
        )
    return Bacterium(
        ax, n_flagella=4, body_len=3.4 * scale, body_wid=1.35 * scale,
        flag_len=5.4 * scale, body_color="#a93226", edge_color="#5e1a12",
        flag_color="#cd6155", flag_lw=1.0, zorder=zorder, body_alpha=0.95,
        wave_speed=wave_speed,
    )
