"""run_and_tumble.mp4 のレンダリング.

上面図（濃度ヒートマップ）に run-and-tumble する群れを重ね，右列に focal 個体の
知覚勾配 g・tumble レート λ・群れ平均濃度（走化性の net climb）の時系列を示す。
アーティストと colorbar は一度だけ構築し，フレーム毎に set_data/set_offsets/
set_UVC で更新する（メモリ肥大・colorbar 再生成を回避）。
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.gridspec import GridSpec

from ._style import setup_fonts
from .bacterium import make_bacterium, tumble_envelope

setup_fonts()


def render(sim: dict, path: str, verbose: bool = True):
    cfg = sim["cfg"]
    field = sim["field"]
    hist = sim["hist"]
    rc = cfg.render
    L = field.L
    T = rc.steps
    N = cfg.agent.n_agents
    focal = cfg.agent.focal
    dt = cfg.agent.dt

    pos = hist["pos"]          # (T, N, 2)
    theta = hist["theta"]      # (T, N)
    gval = hist["g"][:, focal]
    lam = hist["lam"][:, focal]
    cmean = hist["c"].mean(axis=1)  # 群れ平均濃度
    tvec = np.arange(T) * dt

    fig = plt.figure(figsize=rc.runtumble_figsize)
    gs = GridSpec(3, 2, width_ratios=[2.0, 1.0], hspace=0.55, wspace=0.28,
                  left=0.05, right=0.96, top=0.90, bottom=0.10)

    # --- 左: 濃度場 + 群れ ---
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(field.C, origin="lower", extent=[0, L, 0, L],
                   cmap=rc.field_cmap, vmin=0.0, vmax=1.0, aspect="equal")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("栄養濃度 c(x,y)  (規格化)")
    ax.set_title("run-and-tumble 走化性（抽象エージェントベースモデル）", fontsize=11)
    ax.set_xlabel("x"); ax.set_ylabel("y")

    # 栄養源の目印
    for (cx, cy, amp, sig) in cfg.field.sources:
        ax.plot(cx, cy, marker="*", color="darkorange", ms=10 * amp + 4,
                mec="black", mew=0.5, zorder=5)

    # 軌跡トレイル（個体ごとの Line2D）
    trails = []
    for i in range(N):
        color = "crimson" if i == focal else "white"
        lw = 2.0 if i == focal else 0.9
        alpha = 0.95 if i == focal else 0.5
        (ln,) = ax.plot([], [], "-", color=color, lw=lw, alpha=alpha, zorder=3)
        trails.append(ln)

    # 鞭毛を持つ写実的な個体（点マーカーの代わり）。focal は大きく明るい赤。
    tumble_anim = tumble_envelope(hist["tumble"], dt)   # (T,N) 揺らぎ強度
    bacteria = [make_bacterium(ax, focal=(i == focal), scale=1.2, zorder=6)
                for i in range(N)]
    for i in range(N):
        bacteria[i].update(pos[0, i], theta[0, i], 0.0, tumble_anim[0, i])
    ax.set_xlim(0, L); ax.set_ylim(0, L)

    time_txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top",
                       fontsize=9, color="black",
                       bbox=dict(boxstyle="round", fc="white", alpha=0.7))

    # --- 右: 時系列 3段 ---
    ax_g = fig.add_subplot(gs[0, 1])
    ax_l = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[2, 1])

    ax_g.set_title("focal: 知覚勾配 g（≈dc/dt）", fontsize=9)
    ax_g.axhline(0, color="gray", lw=0.6)
    (line_g,) = ax_g.plot([], [], color="teal", lw=1.4)
    ax_g.set_xlim(0, tvec[-1]); ax_g.set_ylim(-3.2, 3.2)
    ax_g.set_ylabel("g", fontsize=8)

    ax_l.set_title("focal: tumble レート λ=λ₀·exp(−βg)", fontsize=9)
    (line_l,) = ax_l.plot([], [], color="purple", lw=1.4)
    ax_l.set_xlim(0, tvec[-1])
    ax_l.set_ylim(0, float(np.percentile(lam, 99)) * 1.15 + 1e-6)
    ax_l.set_ylabel("λ", fontsize=8)

    ax_c.set_title("群れ平均濃度（走化性の net climb）", fontsize=9)
    (line_c,) = ax_c.plot([], [], color="green", lw=1.6)
    ax_c.set_xlim(0, tvec[-1]); ax_c.set_ylim(0, 1.02)
    ax_c.set_xlabel("時間"); ax_c.set_ylabel("平均濃度", fontsize=8)

    for a in (ax_g, ax_l, ax_c):
        a.tick_params(labelsize=7)

    def update(t):
        t0 = max(0, t - rc.trail)
        for i in range(N):
            trails[i].set_data(pos[t0:t + 1, i, 0], pos[t0:t + 1, i, 1])
            bacteria[i].update(pos[t, i], theta[t, i], tvec[t], tumble_anim[t, i])
        time_txt.set_text(f"t = {tvec[t]:5.1f}   step {t}/{T}")
        line_g.set_data(tvec[:t + 1], gval[:t + 1])
        line_l.set_data(tvec[:t + 1], lam[:t + 1])
        line_c.set_data(tvec[:t + 1], cmean[:t + 1])

    writer = FFMpegWriter(fps=rc.fps, metadata={"title": "run-and-tumble chemotaxis"},
                          extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, path, dpi=rc.dpi):
        for t in range(T):
            update(t)
            writer.grab_frame()
            if verbose and (t % 100 == 0 or t == T - 1):
                print(f"      run_and_tumble frame {t + 1}/{T}")
    plt.close(fig)
    return path
