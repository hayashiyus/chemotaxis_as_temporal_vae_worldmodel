"""chemotaxis_sim: run-and-tumble 走化性を「適応的世界モデルエージェント」
（時系列VAE＋世界モデル＋コントローラ）として可視化する教育・研究用パッケージ.

これは抽象的な数理・エージェントベースモデルであり，現実の細菌培養・操作・
改変・病原性・ウェットラボ手順とは無関係。理論的背景は同梱の THEORY_NOTES.md
および chemotaxis_as_temporal_vae_worldmodel.md を参照。
"""

from .config import Config, default_config

__all__ = ["Config", "default_config"]
