"""observation_vs_latent.mp4 のレンダリング（World Models サイトの構成）.

左カラム "Actual observations from the environment.":
  - エージェントが実際に観測している局所濃度場（ヘディング整列の窓）
  - 全体マップ上の位置・進行方向・軌跡
右カラム "What gets encoded into z_t.":
  - VAE による観測窓の再構成画像
  - 潜在ベクトル z_t のヒートマップ帯
  - 2D 潜在空間上の点（軌跡トレイル付き）
  - 解析的ベイズ信念 Z_t のゲージ（§7 R2 の「真の潜在」— 学習潜在と連動）
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.gridspec import GridSpecFromSubplotSpec

from ._style import setup_fonts
from .bacterium import Bacterium, make_bacterium, tumble_envelope

setup_fonts()

TITLE_LEFT = "Actual observations from the environment."
TITLE_RIGHT = "What gets encoded into z_t."


def render(sim: dict, path: str, verbose: bool = True):
    cfg = sim["cfg"]
    field = sim["field"]
    fo = sim["focal"]
    rc = cfg.render
    L = field.L
    T = rc.steps
    dt = cfg.agent.dt

    hist = sim["hist"]
    focal = fo["index"]
    fpos = hist["pos"][:, focal, :]      # (T, 2)
    ftheta = hist["theta"][:, focal]     # (T,)
    patch = fo["patch"]                  # (T, W, W)
    recon = fo["recon"]                  # (T, W, W)
    zt = fo["z"]                         # (T, D)
    z2d = fo["z2d"]                      # (T, 2)
    Zb = fo["Z"]                         # (T,) 信念 P(下降)
    gval = fo["g"]
    lam = fo["lam"]
    D = zt.shape[1]
    ft = tumble_envelope(hist["tumble"], dt)[:, focal]  # (T,) focal の tumble 強度
    tvec = np.arange(T) * dt

    # z のカラースケール（対称）と潜在空間の範囲
    zmax = float(np.abs(zt).max()) + 1e-6
    x2min, x2max = z2d[:, 0].min(), z2d[:, 0].max()
    y2min, y2max = z2d[:, 1].min(), z2d[:, 1].max()
    mx = 0.15 * (x2max - x2min + 1e-6)
    my = 0.15 * (y2max - y2min + 1e-6)

    # --- レイアウト: 上部にヘッダ, 下に左右2カラム ---
    fig = plt.figure(figsize=rc.latent_figsize)
    outer = fig.add_gridspec(1, 2, left=0.045, right=0.975, top=0.86, bottom=0.08,
                             wspace=0.20)

    # 左カラム: 観測窓（上） + 全体マップ（下）
    gl = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0],
                                 height_ratios=[3.0, 2.3], hspace=0.30)
    ax_obs = fig.add_subplot(gl[0])
    ax_map = fig.add_subplot(gl[1])

    # 右カラム: 再構成（上） + z帯 + [潜在空間 | 信念ゲージ]
    gr = GridSpecFromSubplotSpec(3, 2, subplot_spec=outer[0, 1],
                                 height_ratios=[3.0, 0.5, 2.3],
                                 width_ratios=[1.55, 1.0], hspace=0.6, wspace=0.42)
    ax_rec = fig.add_subplot(gr[0, :])
    ax_zst = fig.add_subplot(gr[1, :])
    ax_lat = fig.add_subplot(gr[2, 0])
    ax_bel = fig.add_subplot(gr[2, 1])

    # カラム見出し（大きめ）
    fig.text(0.26, 0.945, TITLE_LEFT, ha="center", va="center", fontsize=12.5)
    fig.text(0.75, 0.945, TITLE_RIGHT, ha="center", va="center", fontsize=12.5)
    fig.suptitle("適応的世界モデルエージェント：観測 o_t と潜在 z_t（走化性 run-and-tumble）",
                 fontsize=11, y=0.995)

    # ---- 左: 観測窓 ----
    im_obs = ax_obs.imshow(patch[0], origin="upper", cmap=rc.patch_cmap,
                           vmin=0.0, vmax=1.0, aspect="equal")
    ax_obs.set_title("観測 o_t: 局所濃度場（進行方向＝上）", fontsize=9)
    ax_obs.set_xticks([]); ax_obs.set_yticks([])
    # 中心に鞭毛を持つエージェント（窓はヘディング整列なので常に上向き）。
    # origin="upper" のため画面上向き＝データ y 減少方向（forward=(0,-1)→θ=-π/2）。
    cW = (cfg.vae.patch - 1) / 2.0
    obs_theta = -np.pi / 2
    obs_bac = Bacterium(ax_obs, n_flagella=5, body_len=3.2, body_wid=1.3,
                        flag_len=4.6, body_color="#e74c3c", edge_color="#7b241c",
                        flag_color="#e67e22", flag_lw=1.4, zorder=6,
                        wave_speed=9.0, body_alpha=0.92)
    obs_bac.update((cW, cW), obs_theta, 0.0, ft[0])

    # ---- 左: 全体マップ ----
    ax_map.imshow(field.C, origin="lower", extent=[0, L, 0, L],
                  cmap=rc.field_cmap, vmin=0.0, vmax=1.0, aspect="equal")
    ax_map.set_title("全体マップ：位置・進行方向・軌跡", fontsize=9)
    ax_map.set_xticks([]); ax_map.set_yticks([])
    (map_trail,) = ax_map.plot([], [], "-", color="crimson", lw=1.4, alpha=0.9)
    map_bac = make_bacterium(ax_map, focal=True, scale=1.4, zorder=6)
    map_bac.update(fpos[0], ftheta[0], 0.0, ft[0])

    # ---- 右: 再構成 ----
    im_rec = ax_rec.imshow(recon[0], origin="upper", cmap=rc.patch_cmap,
                           vmin=0.0, vmax=1.0, aspect="equal")
    ax_rec.set_title("decode(z_t): 潜在からの再構成（不可逆圧縮）", fontsize=9)
    ax_rec.set_xticks([]); ax_rec.set_yticks([])

    # ---- 右: z_t ヒートマップ帯 ----
    im_z = ax_zst.imshow(zt[0][None, :], cmap=rc.codemap, vmin=-zmax, vmax=zmax,
                         aspect="auto")
    ax_zst.set_title(f"潜在ベクトル z_t（{D}次元）", fontsize=9)
    ax_zst.set_yticks([])
    ax_zst.set_xticks(range(D))
    ax_zst.set_xticklabels([f"z{j+1}" for j in range(D)], fontsize=6)
    cb_z = fig.colorbar(im_z, ax=ax_zst, fraction=0.08, pad=0.02)
    cb_z.ax.tick_params(labelsize=6)

    # ---- 右: 2D 潜在空間 ----
    ax_lat.plot(z2d[:, 0], z2d[:, 1], color="0.8", lw=0.6, alpha=0.7, zorder=1)  # 全軌跡（薄）
    (lat_trail,) = ax_lat.plot([], [], "-", color="steelblue", lw=1.3, alpha=0.9, zorder=2)
    cmap_bel = plt.get_cmap("RdYlGn_r")
    lat_pt = ax_lat.scatter([z2d[0, 0]], [z2d[0, 1]], s=90,
                            c=[Zb[0]], cmap=cmap_bel, vmin=0.0, vmax=1.0,
                            edgecolors="black", linewidths=0.8, zorder=3)
    ax_lat.set_title("潜在空間 z_t の2D射影", fontsize=9)
    ax_lat.set_xlim(x2min - mx, x2max + mx)
    ax_lat.set_ylim(y2min - my, y2max + my)
    ax_lat.set_xlabel("PC1", fontsize=7); ax_lat.set_ylabel("PC2", fontsize=7)
    ax_lat.tick_params(labelsize=6)

    # ---- 右: 信念ゲージ Z_t ----
    ax_bel.set_title("信念 Z_t", fontsize=9, pad=6)
    ax_bel.set_xlim(0, 1); ax_bel.set_ylim(0, 1)
    ax_bel.set_xticks([])
    ax_bel.set_yticks([0, 0.5, 1.0])
    ax_bel.tick_params(labelsize=6)
    # 背景の登坂/下降ゾーン
    ax_bel.axhspan(0.0, 0.5, color="#d7f0d7", zorder=0)
    ax_bel.axhspan(0.5, 1.0, color="#f6d9d9", zorder=0)
    ax_bel.axhline(0.5, color="gray", lw=0.7, ls="--")
    ax_bel.text(0.94, 0.80, "下降", ha="right", va="center", fontsize=6.5, color="#a03030")
    ax_bel.text(0.94, 0.20, "登坂", ha="right", va="center", fontsize=6.5, color="#308030")
    bel_bar = ax_bel.bar([0.35], [Zb[0]], width=0.42, color=cmap_bel(Zb[0]),
                         edgecolor="black", linewidth=0.8, zorder=2)[0]
    # 値テキストはバー上端のすぐ上に置き，パネル内・タイトル下に収める
    bel_txt = ax_bel.text(0.35, 0.5, "", ha="center", va="bottom", fontsize=8,
                          fontweight="bold", zorder=3)

    # 下部の状態テキスト
    info = fig.text(0.5, 0.025, "", ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="round", fc="#f0f0f0", alpha=0.9))

    def update(t):
        im_obs.set_data(patch[t])
        im_rec.set_data(recon[t])
        im_z.set_data(zt[t][None, :])

        t0 = max(0, t - rc.trail)
        map_trail.set_data(fpos[t0:t + 1, 0], fpos[t0:t + 1, 1])
        map_bac.update(fpos[t], ftheta[t], tvec[t], ft[t])
        obs_bac.update((cW, cW), obs_theta, tvec[t], ft[t])

        lat_trail.set_data(z2d[t0:t + 1, 0], z2d[t0:t + 1, 1])
        lat_pt.set_offsets(z2d[t])
        lat_pt.set_array(np.array([Zb[t]]))

        bel_bar.set_height(Zb[t])
        bel_bar.set_color(cmap_bel(Zb[t]))
        bel_txt.set_text(f"{Zb[t]:.2f}")
        bel_txt.set_position((0.35, min(Zb[t] + 0.02, 0.90)))

        info.set_text(
            f"t={t*dt:5.1f}   知覚勾配 g={gval[t]:+.2f}   tumble レート λ={lam[t]:.2f}   "
            f"信念 Z_t={Zb[t]:.2f}"
        )

    writer = FFMpegWriter(fps=rc.fps, metadata={"title": "observation vs latent z_t"},
                          extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, path, dpi=rc.dpi):
        for t in range(T):
            update(t)
            writer.grab_frame()
            if verbose and (t % 100 == 0 or t == T - 1):
                print(f"      observation_vs_latent frame {t + 1}/{T}")
    plt.close(fig)
    return path
