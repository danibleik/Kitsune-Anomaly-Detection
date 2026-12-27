"""Result charts, saved as PNG files."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e1e0d9"
BLUE = "#257de0"


def horizontal_bars(values, title, path, notes=None):
    """Draw percentages as bars, labelled directly."""
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(values) + 1.1), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    names = list(values)[::-1]
    for row, name in enumerate(names):
        ax.barh(row, 100 * values[name], height=0.55, color=BLUE)
        note = f"  {notes[name]}" if notes else ""
        ax.text(100 * values[name] + 1, row, f"{100 * values[name]:.1f}%{note}",
                va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(names)), names, color=INK, fontsize=10)
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], color=MUTED, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
