"""観測窓を潜在 z_t に符号化する小型 VAE（World Models の V=Vision に対応）.

エゴセントリック観測パッチ（W×W）を低次元潜在 z_t に符号化し，再構成する。
これは §3 の「放射（emission）＝エンコーダ・デコーダ」，World Models の
「What gets encoded into z_t」パネルの中身に対応する。

2つの実装が同一インターフェース（encode / decode / reconstruct / project2d）を
公開する:
  - TorchVAE : MLP β-VAE（KL ウォームアップ, CPU, 数十秒で収束）
  - PCALatentModel : torch 不在／学習不安定時のフォールバック（SVD による線形版）

注記（理論ノート R1/R8）: 本 VAE は誤差逆伝播で学習する点で，[P2] の固定尤度・
[P3] の構造既知（解析的濾波）とは学習アルゴリズムが異なる。ここでの z_t は
World Models 流の「学習された視覚潜在」であり，belief.py の解析的信念 Z_t
（§7 R2 の「真の潜在」）とは別物である（両者が連動することを可視化で示す）。
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False

from .config import VAEConfig


# --------------------------------------------------------------------------
# 共通: 学習潜在に対する固定2D射影（可視化用の「潜在空間」）
# --------------------------------------------------------------------------
class _PCAProjection:
    """潜在ベクトル集合に主成分分析を当て，固定の2D射影を与える.

    注: float64 に揃えて matmul する（numpy 2.0 + Accelerate BLAS で float32
    matmul が誤った FPE 警告を出す既知の挙動を回避）。
    """

    def __init__(self, Z: np.ndarray):
        Z = np.asarray(Z, dtype=np.float64)
        self.mean = Z.mean(axis=0)
        Zc = Z - self.mean
        # SVD による主成分（右特異ベクトル）
        _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
        self.comp = Vt[:2]                       # (2, latent_dim)
        # numpy 2.0 + Accelerate BLAS は有限入力の matmul でも誤 FPE 警告を出すため抑止
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            proj = Zc @ self.comp.T               # (n, 2)
        # 描画スケール安定化のための標準化
        self.scale = proj.std(axis=0) + 1e-9

    def __call__(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return ((Z - self.mean) @ self.comp.T) / self.scale


# --------------------------------------------------------------------------
# Torch MLP β-VAE
# --------------------------------------------------------------------------
if _HAS_TORCH:

    class _MLPVAE(nn.Module):
        def __init__(self, d_in: int, hidden: int, latent: int):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(d_in, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
            )
            self.mu = nn.Linear(hidden, latent)
            self.logvar = nn.Linear(hidden, latent)
            self.dec = nn.Sequential(
                nn.Linear(latent, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, d_in), nn.Sigmoid(),  # 出力は [0,1]
            )

        def encode(self, x):
            h = self.enc(x)
            return self.mu(h), self.logvar(h)

        def decode(self, z):
            return self.dec(z)

        def forward(self, x):
            mu, logvar = self.encode(x)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            return self.decode(z), mu, logvar


class TorchVAE:
    """MLP β-VAE のラッパ（同一インターフェース）."""

    def __init__(self, cfg: VAEConfig, seed: int):
        self.cfg = cfg
        self.W = cfg.patch
        self.d_in = cfg.patch * cfg.patch
        self.latent_dim = cfg.latent_dim
        torch.manual_seed(seed)
        self.model = _MLPVAE(self.d_in, cfg.hidden, cfg.latent_dim)
        self.in_mean = 0.0
        self.in_std = 1.0
        self.proj = None
        self.train_losses = []

    # ---- 入力の標準化（グローバル） ----
    def _standardize(self, X):
        return (X - self.in_mean) / self.in_std

    def fit(self, patches: np.ndarray):
        """patches: (n, W, W) in [0,1]. 学習して自身を返す."""
        cfg = self.cfg
        X = patches.reshape(len(patches), -1).astype(np.float32)
        self.in_mean = float(X.mean())
        self.in_std = float(X.std() + 1e-6)
        Xs = self._standardize(X)

        Xt = torch.from_numpy(Xs)
        Yt = torch.from_numpy(X)  # 再構成ターゲットは元の [0,1]
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        n = len(X)
        self.model.train()
        for ep in range(cfg.epochs):
            # KL ウォームアップ（0 → beta_max）
            beta = cfg.beta_max * min(1.0, (ep + 1) / max(1, cfg.kl_warmup))
            perm = torch.randperm(n)
            ep_loss = 0.0
            for i in range(0, n, cfg.batch):
                idx = perm[i:i + cfg.batch]
                xb, yb = Xt[idx], Yt[idx]
                recon, mu, logvar = self.model(xb)
                rec = ((recon - yb) ** 2).sum(dim=1).mean()
                kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1)).mean()
                loss = rec + beta * kl
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += float(loss) * len(idx)
            self.train_losses.append(ep_loss / n)

        # 学習潜在で2D射影を固定
        self.model.eval()
        Zmu = self.encode(patches)
        self.proj = _PCAProjection(Zmu)
        return self

    def encode(self, patches: np.ndarray) -> np.ndarray:
        """(n,W,W) or (W,W) → 潜在平均 μ (n, latent) or (latent,)."""
        single = patches.ndim == 2
        X = np.atleast_2d(patches.reshape(-1, self.d_in)).astype(np.float32)
        Xs = self._standardize(X)
        with torch.no_grad():
            mu, _ = self.model.encode(torch.from_numpy(Xs))
        z = mu.numpy()
        return z[0] if single else z

    def decode(self, z: np.ndarray) -> np.ndarray:
        single = z.ndim == 1
        Z = np.atleast_2d(z).astype(np.float32)
        with torch.no_grad():
            out = self.model.decode(torch.from_numpy(Z)).numpy()
        out = out.reshape(-1, self.W, self.W)
        return out[0] if single else out

    def reconstruct(self, patch: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(patch))

    def project2d(self, z: np.ndarray) -> np.ndarray:
        return self.proj(np.atleast_2d(z))


# --------------------------------------------------------------------------
# PCA フォールバック（線形；同一インターフェース）
# --------------------------------------------------------------------------
class PCALatentModel:
    """SVD による線形潜在モデル（torch 不在／不安定時のフォールバック）."""

    def __init__(self, cfg: VAEConfig):
        self.cfg = cfg
        self.W = cfg.patch
        self.d_in = cfg.patch * cfg.patch
        self.latent_dim = cfg.latent_dim
        self.mean = None
        self.comp = None       # (latent_dim, d_in)
        self.proj = None
        self.train_losses = []

    def fit(self, patches: np.ndarray):
        X = patches.reshape(len(patches), -1).astype(np.float64)
        self.mean = X.mean(axis=0)
        Xc = X - self.mean
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.comp = Vt[:self.latent_dim]           # (k, d_in)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            Z = Xc @ self.comp.T
            Xr = Z @ self.comp + self.mean          # 再構成 MSE（記録用）
        self.train_losses.append(float(((Xr - X) ** 2).sum(axis=1).mean()))
        self.proj = _PCAProjection(Z)
        return self

    def encode(self, patches: np.ndarray) -> np.ndarray:
        single = patches.ndim == 2
        X = np.atleast_2d(patches.reshape(-1, self.d_in)).astype(np.float64)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            Z = (X - self.mean) @ self.comp.T
        return Z[0] if single else Z

    def decode(self, z: np.ndarray) -> np.ndarray:
        single = z.ndim == 1
        Z = np.atleast_2d(z).astype(np.float64)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            X = Z @ self.comp + self.mean
        X = np.clip(X, 0.0, 1.0).reshape(-1, self.W, self.W)
        return X[0] if single else X

    def reconstruct(self, patch: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(patch))

    def project2d(self, z: np.ndarray) -> np.ndarray:
        return self.proj(np.atleast_2d(z))


# --------------------------------------------------------------------------
# ファクトリ
# --------------------------------------------------------------------------
def build_latent_model(cfg: VAEConfig, patches: np.ndarray, seed: int):
    """torch VAE を試み，失敗時は PCA にフォールバック. (model, kind) を返す."""
    if cfg.use_torch and _HAS_TORCH:
        try:
            model = TorchVAE(cfg, seed).fit(patches)
            final = model.train_losses[-1]
            if not np.isfinite(final):
                raise RuntimeError("VAE 損失が非有限（発散）")
            return model, "torch-vae"
        except Exception as e:  # pragma: no cover
            print(f"[vae] torch 学習に失敗 → PCA フォールバック: {e}")
    return PCALatentModel(cfg).fit(patches), "pca"
