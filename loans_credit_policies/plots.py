"""Cookiecutter Data Science plotting utilities & official Dracula visual theme."""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

DRACULA_BG = "#282a36"
DRACULA_CURRENT_LINE = "#44475a"
DRACULA_FG = "#f8f8f2"
DRACULA_COMMENT = "#6272a4"
DRACULA_CYAN = "#8be9fd"
DRACULA_GREEN = "#50fa7b"
DRACULA_ORANGE = "#ffb86c"
DRACULA_PINK = "#ff79c6"
DRACULA_PURPLE = "#bd93f9"
DRACULA_RED = "#ff5555"
DRACULA_YELLOW = "#f1fa8c"

DRACULA_COLORS: dict[str, str] = {
    "background": DRACULA_BG,
    "current_line": DRACULA_CURRENT_LINE,
    "foreground": DRACULA_FG,
    "comment": DRACULA_COMMENT,
    "cyan": DRACULA_CYAN,
    "green": DRACULA_GREEN,
    "orange": DRACULA_ORANGE,
    "pink": DRACULA_PINK,
    "purple": DRACULA_PURPLE,
    "red": DRACULA_RED,
    "yellow": DRACULA_YELLOW,
}

PALETTE: list[str] = [
    DRACULA_PURPLE,
    DRACULA_PINK,
    DRACULA_CYAN,
    DRACULA_GREEN,
    DRACULA_ORANGE,
    DRACULA_RED,
    DRACULA_YELLOW,
]


def apply_dracula_theme(dpi: int = 130) -> None:
    """Apply the official Dracula dark palette and rcParams globally."""
    sns.set_theme(style="darkgrid", palette=PALETTE)
    plt.rcParams.update(
        {
            "figure.dpi": dpi,
            "figure.facecolor": DRACULA_BG,
            "axes.facecolor": DRACULA_BG,
            "savefig.facecolor": DRACULA_BG,
            "savefig.edgecolor": DRACULA_BG,
            "axes.edgecolor": DRACULA_COMMENT,
            "axes.linewidth": 0.8,
            "axes.labelcolor": DRACULA_FG,
            "axes.titlecolor": DRACULA_FG,
            "text.color": DRACULA_FG,
            "xtick.color": DRACULA_FG,
            "ytick.color": DRACULA_FG,
            "grid.color": DRACULA_CURRENT_LINE,
            "grid.alpha": 0.65,
            "grid.linestyle": "--",
            "legend.facecolor": DRACULA_CURRENT_LINE,
            "legend.edgecolor": DRACULA_COMMENT,
            "legend.labelcolor": DRACULA_FG,
            "legend.framealpha": 0.92,
            "patch.edgecolor": DRACULA_BG,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
        }
    )


def apply_institutional_theme(dpi: int = 130) -> None:
    """Backward-compatible alias for the project-wide Dracula theme."""
    apply_dracula_theme(dpi=dpi)
