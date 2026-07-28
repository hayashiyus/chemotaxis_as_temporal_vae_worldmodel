"""run-and-tumble エージェント群と適応コントローラ.

各個体は一定速度で run（直進＋微小回転拡散）し，確率的に tumble（再配向）する。
tumble レートは「過去観測からの局所濃度変化推定」に適応的に依存する:

  1. 雑音付き濃度センサ    Y_t = c(p_t) + η        （§5.1 の観測モデルの離散版）
  2. 時間比較（速/遅 EMA） g_raw = EMA_fast − EMA_slow  （知覚 dc/dt）
  3. 規格化              g = g_raw / RMS(g_raw)        （場スケール非依存，O(1)）
  4. 適応 tumble レート   λ = λ0 · exp(−β g)            （§5.3 の指数形／KL制御）
  5. tumble 確率          p = 1 − exp(−λ dt)

登坂中（g>0）は λ が下がり run が長く続き，下降中（g<0）は λ が上がり頻繁に
再配向する。これが古典的な E. coli 型の biased random walk（走化性）を生む。

信念フィルタ（belief.BeliefFilter）は各個体に付随して並走し，理論アンカー
Z_t=P(下降中) を与える（コントローラの行動決定とは分離）。
"""

from __future__ import annotations

import numpy as np

from .belief import BeliefFilter
from .config import AgentConfig, BeliefConfig
from .field import ConcentrationField


def _wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))


class Swarm:
    """N個体の run-and-tumble 群れ（物理はベクトル化，信念は個体ごと）."""

    def __init__(
        self,
        acfg: AgentConfig,
        bcfg: BeliefConfig,
        field: ConcentrationField,
        rng: np.random.Generator,
    ):
        self.acfg = acfg
        self.field = field
        self.rng = rng
        N = acfg.n_agents

        # 初期配置: 低濃度側にガウス散布（領域内にクランプ）
        cx, cy = acfg.init_center
        self.pos = np.empty((N, 2))
        self.pos[:, 0] = np.clip(rng.normal(cx, acfg.init_spread, N), 1.0, field.L - 1.0)
        self.pos[:, 1] = np.clip(rng.normal(cy, acfg.init_spread, N), 1.0, field.L - 1.0)
        self.theta = rng.uniform(-np.pi, np.pi, N)

        # 時間比較フィルタの内部状態（最初の観測で初期化）
        self.ema_fast = None
        self.ema_slow = None
        self.gscale2 = np.full(N, 0.02 ** 2)  # g の RMS^2（小さな正値で初期化）

        # 個体ごとの信念フィルタ
        self.beliefs = [BeliefFilter(bcfg) for _ in range(N)]
        self.lam = np.full(N, acfg.lambda0)  # 直近の tumble レート（信念の遷移に使用）

    # ---- 1ステップ更新 ----
    def step(self):
        """1ステップ進め，この時刻の観測量を dict で返す（描画用履歴に格納）."""
        a = self.acfg
        dt = a.dt
        N = self.pos.shape[0]

        # (1) センサ観測（現在位置で）
        c_here = self.field.concentration(self.pos[:, 0], self.pos[:, 1])
        Y = c_here + self.rng.normal(0.0, a.sensor_noise, N)

        # (2) 時間比較（速/遅 EMA）
        if self.ema_fast is None:
            self.ema_fast = Y.copy()
            self.ema_slow = Y.copy()
        af = dt / a.tau_fast
        as_ = dt / a.tau_slow
        self.ema_fast += af * (Y - self.ema_fast)
        self.ema_slow += as_ * (Y - self.ema_slow)
        g_raw = self.ema_fast - self.ema_slow

        # (3) 規格化（RMS 追従で場スケール非依存に）
        ag = dt / a.tau_gscale
        self.gscale2 += ag * (g_raw ** 2 - self.gscale2)
        g = g_raw / (np.sqrt(self.gscale2) + 1e-9)
        g = np.clip(g, -5.0, 5.0)

        # (4) 適応 tumble レート λ = λ0 exp(−β g)（指数を先にクリップ）
        expo = np.clip(-a.beta * g, -a.exp_clip, a.exp_clip)
        lam = a.lambda0 * np.exp(expo)
        self.lam = lam

        # (5) tumble 確率と判定
        p_tumble = 1.0 - np.exp(-lam * dt)
        do_tumble = self.rng.random(N) < p_tumble

        # 信念更新（行動条件付き: 現 λ を遷移に渡す）
        Z = np.empty(N)
        for i in range(N):
            Z[i] = self.beliefs[i].update(float(g[i]), float(lam[i]), dt)

        # ヘディング更新: tumble は一様再配向，run は微小回転拡散
        new_theta = self.theta.copy()
        n_tumble = int(do_tumble.sum())
        if n_tumble > 0:
            new_theta[do_tumble] = self.rng.uniform(-np.pi, np.pi, n_tumble)
        run_mask = ~do_tumble
        n_run = int(run_mask.sum())
        if n_run > 0:
            new_theta[run_mask] += a.rot_diffusion * np.sqrt(dt) * self.rng.standard_normal(n_run)
        self.theta = _wrap_angle(new_theta)

        # 前進
        self.pos[:, 0] += a.speed * np.cos(self.theta) * dt
        self.pos[:, 1] += a.speed * np.sin(self.theta) * dt

        # 境界反射（位置を折り返し，対応する速度成分を反転）
        self._reflect()

        return {
            "pos": self.pos.copy(),
            "theta": self.theta.copy(),
            "g": g.copy(),
            "lam": lam.copy(),
            "Z": Z,
            "c": c_here.copy(),
            "tumble": do_tumble.copy(),
            "p_tumble": p_tumble.copy(),
        }

    def _reflect(self):
        L = self.field.L
        vx = np.cos(self.theta)
        vy = np.sin(self.theta)
        x, y = self.pos[:, 0], self.pos[:, 1]

        lo = x < 0.0
        hi = x > L
        x[lo] = -x[lo]
        x[hi] = 2 * L - x[hi]
        vx[lo | hi] = -vx[lo | hi]

        lo = y < 0.0
        hi = y > L
        y[lo] = -y[lo]
        y[hi] = 2 * L - y[hi]
        vy[lo | hi] = -vy[lo | hi]

        self.theta = np.arctan2(vy, vx)


def simulate(cfg, field: ConcentrationField, rng: np.random.Generator) -> dict:
    """群れを steps ステップ回し，全履歴を numpy 配列で返す.

    Returns 各キー shape:
      pos      (T, N, 2)
      theta    (T, N)
      g        (T, N)
      lam      (T, N)
      Z        (T, N)
      c        (T, N)
      tumble   (T, N) bool
      p_tumble (T, N)
    """
    swarm = Swarm(cfg.agent, cfg.belief, field, rng)
    T = cfg.render.steps
    N = cfg.agent.n_agents

    hist = {
        "pos": np.empty((T, N, 2)),
        "theta": np.empty((T, N)),
        "g": np.empty((T, N)),
        "lam": np.empty((T, N)),
        "Z": np.empty((T, N)),
        "c": np.empty((T, N)),
        "tumble": np.empty((T, N), dtype=bool),
        "p_tumble": np.empty((T, N)),
    }
    for t in range(T):
        out = swarm.step()
        for k in hist:
            hist[k][t] = out[k]
    return hist
