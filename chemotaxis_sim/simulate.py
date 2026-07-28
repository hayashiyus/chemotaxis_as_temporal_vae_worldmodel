"""1本のシードされた軌跡を一度だけ生成し，両動画のデータを整合させて返す.

手順:
  1. 濃度場を構築
  2. 学習用エゴセントリックパッチを全域・全ヘディングからサンプル
  3. 潜在モデル（VAE / PCA フォールバック）を学習
  4. 群れを run-and-tumble シミュレーション（全履歴を保存）
  5. focal 個体について各時刻の観測窓を再現し，z_t・再構成・2D射影を計算
"""

from __future__ import annotations

import numpy as np

from .agent import simulate as simulate_swarm
from .field import ConcentrationField
from .vae import build_latent_model


def sample_training_patches(field: ConcentrationField, vcfg, rng: np.random.Generator) -> np.ndarray:
    """場の全域・全ヘディングからエゴセントリック観測窓をサンプル."""
    n = vcfg.n_train_patches
    xs = rng.uniform(0.0, field.L, n)
    ys = rng.uniform(0.0, field.L, n)
    ths = rng.uniform(-np.pi, np.pi, n)
    patches = np.empty((n, vcfg.patch, vcfg.patch))
    for i in range(n):
        patches[i] = field.egocentric_patch(
            (xs[i], ys[i]), ths[i], vcfg.patch_extent, vcfg.patch
        )
    return patches


def run_simulation(cfg, verbose: bool = True) -> dict:
    """全データを束ねた dict を返す."""
    rng = np.random.default_rng(cfg.seed)

    if verbose:
        print("[1/5] 濃度場を構築 ...")
    field = ConcentrationField(cfg.field, rng)

    if verbose:
        print(f"[2/5] 学習パッチをサンプル (n={cfg.vae.n_train_patches}) ...")
    patches = sample_training_patches(field, cfg.vae, rng)

    if verbose:
        print("[3/5] 潜在モデル（VAE）を学習 ...")
    model, kind = build_latent_model(cfg.vae, patches, cfg.seed)
    if verbose:
        print(f"      → モデル種別: {kind}, 最終損失={model.train_losses[-1]:.4f}")

    if verbose:
        print(f"[4/5] 群れをシミュレーション (N={cfg.agent.n_agents}, T={cfg.render.steps}) ...")
    hist = simulate_swarm(cfg, field, rng)

    if verbose:
        print("[5/5] focal 個体の観測を z_t に符号化 ...")
    focal = cfg.agent.focal
    T = cfg.render.steps
    W = cfg.vae.patch
    ext = cfg.vae.patch_extent

    focal_patch = np.empty((T, W, W))
    focal_recon = np.empty((T, W, W))
    focal_z = np.empty((T, cfg.vae.latent_dim))
    for t in range(T):
        p = field.egocentric_patch(hist["pos"][t, focal], hist["theta"][t, focal], ext, W)
        focal_patch[t] = p
        z = model.encode(p)
        focal_z[t] = z
        focal_recon[t] = model.decode(z)
    focal_z2d = model.project2d(focal_z)  # (T, 2)

    return {
        "cfg": cfg,
        "field": field,
        "model": model,
        "model_kind": kind,
        "train_patches": patches,
        "hist": hist,
        "focal": {
            "index": focal,
            "patch": focal_patch,
            "recon": focal_recon,
            "z": focal_z,
            "z2d": focal_z2d,
            "Z": hist["Z"][:, focal],
            "g": hist["g"][:, focal],
            "lam": hist["lam"][:, focal],
            "c": hist["c"][:, focal],
        },
    }
