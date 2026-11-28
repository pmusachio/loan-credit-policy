"""Cookiecutter Data Science plotting utilities & institutional visual theme."""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

PALETTE: list[str] = ["#1f4e78", "#d95f02", "#1b9e77", "#7570b3", "#e68a00", "#34495e"]


def apply_institutional_theme(dpi: int = 130) -> None:
    sns.set_theme(style="whitegrid", palette=PALETTE)
    plt.rcParams.update(
        {
            "figure.dpi": dpi,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
        }
    )
