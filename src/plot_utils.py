"""
Shared plotting helpers for the CIFAR-100 figure scripts: style, the rule
palette and display names, and rcParams.
"""

import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt


# -----------------------------------------------------------------------
# Default style applied on import
# -----------------------------------------------------------------------
# Use seaborn-v0_8-darkgrid as the project-wide default plotting style.
# Set DS4CL_NO_PLOT_STYLE=1 in the environment to opt out (e.g. when
# embedding in a notebook that already configures its own style).
_DEFAULT_STYLE = "seaborn-v0_8-darkgrid"
if not os.environ.get("DS4CL_NO_PLOT_STYLE"):
    try:
        plt.style.use(_DEFAULT_STYLE)
    except (OSError, ValueError):
        # Older matplotlib versions may not ship the seaborn-v0_8-* styles.
        pass


# -----------------------------------------------------------------------
# Rule palette
# -----------------------------------------------------------------------
# Keys are the rule ids used in results/reweight/*.csv.
COLORS: Dict[str, str] = {
    "novelty":  "#0072B2",
    "residual": "#D55E00",
    "uniform":  "#7F7F7F",
}

# Iteration order for the two score rules; it sets row order in the sweep CSVs.
SCORE_RULES: Tuple[str, ...] = ("novelty", "residual")

RULE_LABEL: Dict[str, str] = {
    "novelty":  "Novelty",
    "residual": "Residual",
    "uniform":  "Uniform",
}


# -----------------------------------------------------------------------
# Matplotlib setup
# -----------------------------------------------------------------------

def setup_rcparams() -> None:
    """Apply shared rcParams tweaks on top of the import-time style.

    Importing this module already applies seaborn-v0_8-darkgrid (unless
    DS4CL_NO_PLOT_STYLE is set). This function adjusts font sizes, line
    widths, and legend framing for publication-ready defaults; it can
    be called again any time after the user changes plt.rcParams.
    """
    plt.rcParams.update({
        "figure.dpi":        120,
        "savefig.dpi":       200,
        "font.size":         10,
        "axes.titlesize":    11,
        "axes.labelsize":    10,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "legend.fontsize":   9,
        "legend.frameon":    False,
        "lines.linewidth":   1.6,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "pdf.fonttype":      42,   # embed TrueType so PDF text is selectable
        "ps.fonttype":       42,
    })
