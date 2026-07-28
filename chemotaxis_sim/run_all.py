"""エントリポイント: VAE学習 → シミュレーション → 2つの mp4 生成 → 検証.

使い方:
    python3 -m chemotaxis_sim.run_all              # 既定設定でフル実行
    python3 chemotaxis_sim/run_all.py --quick      # 短尺の動作確認

本スクリプトは抽象的・教育的な計算モデルのデモを生成するものであり，現実の
細菌培養・操作・改変・病原性・ウェットラボ手順とは一切関係しない。
"""

from __future__ import annotations

import argparse
import os
import sys

# パッケージ単体実行（python3 chemotaxis_sim/run_all.py）にも対応
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from chemotaxis_sim.config import default_config
from chemotaxis_sim.render_latent import render as render_latent
from chemotaxis_sim.render_runtumble import render as render_runtumble
from chemotaxis_sim.simulate import run_simulation


def verify(sim: dict) -> bool:
    """数値的健全性の簡易検証（net climb, 信念範囲, VAE損失）."""
    hist = sim["hist"]
    cmean = hist["c"].mean(axis=1)
    early = cmean[: max(1, len(cmean) // 10)].mean()
    late = cmean[-max(1, len(cmean) // 10):].mean()
    climb = late - early
    Z = hist["Z"]
    ok = True

    print("\n=== 検証 ===")
    print(f"群れ平均濃度: 序盤 {early:.3f} → 終盤 {late:.3f}  (Δ={climb:+.3f})")
    if climb <= 0.02:
        print("  ⚠ net climb が小さい（走化性が弱い可能性）")
        ok = False
    else:
        print("  ✓ net climb 正（走化性が機能）")

    print(f"信念 Z_t 範囲: [{Z.min():.4f}, {Z.max():.4f}]  平均 {Z.mean():.3f}")
    if not (0.0 <= Z.min() and Z.max() <= 1.0 and np.isfinite(Z).all()):
        print("  ⚠ Z_t が [0,1] を外れる/非有限")
        ok = False
    else:
        print("  ✓ Z_t は [0,1] に収まる")

    loss = sim["model"].train_losses[-1]
    print(f"潜在モデル: {sim['model_kind']}  最終損失 {loss:.4f}")
    if not np.isfinite(loss):
        ok = False
    return ok


def main():
    ap = argparse.ArgumentParser(description="走化性=時系列VAE世界モデル デモ生成")
    ap.add_argument("--quick", action="store_true", help="短尺（動作確認用）")
    ap.add_argument("--no-torch", action="store_true", help="VAEを使わずPCAフォールバック")
    ap.add_argument("--outdir", default=None, help="出力ディレクトリ")
    args = ap.parse_args()

    cfg = default_config()
    if args.quick:
        cfg.render.steps = 160
        cfg.vae.n_train_patches = 2000
        cfg.vae.epochs = 15
    if args.no_torch:
        cfg.vae.use_torch = False
    if args.outdir:
        cfg.outdir = args.outdir
    os.makedirs(cfg.outdir, exist_ok=True)

    sim = run_simulation(cfg)
    ok = verify(sim)

    print("\n=== 動画レンダリング ===")
    p1 = os.path.join(cfg.outdir, "run_and_tumble.mp4")
    p2 = os.path.join(cfg.outdir, "observation_vs_latent.mp4")
    print("[A] run_and_tumble.mp4 ...")
    render_runtumble(sim, p1)
    print("[B] observation_vs_latent.mp4 ...")
    render_latent(sim, p2)

    print("\n=== 完了 ===")
    for p in (p1, p2):
        sz = os.path.getsize(p) if os.path.exists(p) else 0
        print(f"  {p}  ({sz/1024:.0f} KB)")
    print("検証:", "OK" if ok else "要確認（上記警告を参照）")


if __name__ == "__main__":
    main()
