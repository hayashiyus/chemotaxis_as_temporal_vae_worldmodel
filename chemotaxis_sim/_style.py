"""matplotlib のスタイル設定（日本語フォント等）.

macOS の CJK 対応フォントを自動選択し，日本語ラベルが豆腐（□）にならないよう
にする。renderer から import 時に一度だけ適用される。
"""

from __future__ import annotations

import matplotlib
import matplotlib.font_manager as fm

_CJK_CANDIDATES = [
    "Hiragino Sans",
    "Hiragino Maru Gothic Pro",
    "YuGothic",
    "Apple SD Gothic Neo",
    "AppleGothic",
    "Noto Sans CJK JP",
]


def setup_fonts() -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in _CJK_CANDIDATES if c in available), None)
    if chosen is not None:
        matplotlib.rcParams["font.family"] = chosen
    matplotlib.rcParams["axes.unicode_minus"] = False  # 負号の豆腐回避
    matplotlib.rcParams["figure.facecolor"] = "white"
    matplotlib.rcParams["savefig.facecolor"] = "white"
    return chosen or "default"
