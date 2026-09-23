"""
Shared plotting helpers for example scripts.

Keeps a single source of truth for method colors, display names, and
matplotlib rcParams so that exp1, exp2, and any future plotting scripts
stay visually consistent without duplicating registries.
"""

import os
from typing import Dict, Iterable, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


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
# Method identity tables (single source of truth across all plotting code)
# -----------------------------------------------------------------------

# Colors are keyed by *display name* so scripts that already hold
# "Random"/"Score A (norm)" as labels can look up directly.
METHOD_COLORS: Dict[str, str] = {
    "Random":   "#888888",
    "Residual": "#E07070",
    "Novelty":  "#5DBB8A",
}

# Maps the internal method id (as stored in sweep CSVs) to the display name
# used as the METHOD_COLORS key and in plot legends.
METHOD_DISPLAY: Dict[str, str] = {
    "random":   "Random",
    "residual": "Residual",
    "novelty":  "Novelty",
}

# Canonical plotting order.
METHOD_ORDER: List[str] = [
    "random",
    "residual",
    "novelty",
]

# Marker shape per pair_type (scatter plots).
PAIR_TYPE_MARKERS: Dict[str, str] = {
    "superclass": "o",
    "random":     "^",
}

# Y-axis labels for the three primary continual-learning metrics.
METRIC_DISPLAY: Dict[str, str] = {
    "retention":  r"Retention $\Delta\epsilon^{RT}$",
    "task2_perf": r"Task-2 Performance $\Delta\epsilon^{T2}$",
    "joint_J":    r"Joint $J$",
}


# -----------------------------------------------------------------------
# NeurIPS paper palette (Section 5.1 figures)
# -----------------------------------------------------------------------
# Short display names and colors for the three-score subset used in the
# paper figures.  Two color sets: "theory" for dark-background theory
# panels, "experiment" for light-background experiment scatter plots.

NEURIPS_DISPLAY: Dict[str, str] = {
    "random":   "Random",
    "residual": "Residual",
    "novelty":  "Novelty",
}

NEURIPS_COLORS_THEORY: Dict[str, str] = {
    "Random":   "#3A3A3A",
    "Residual": "#A88AED",
    "Novelty":  "#CBD83B",
}

NEURIPS_COLORS_EXPERIMENT: Dict[str, str] = {
    "Random":   "#6B6B6B",
    "Residual": "#985DC7",
    "Novelty":  "#849A28",
}

# Default to experiment set (most common use in plotting scripts).
NEURIPS_COLORS: Dict[str, str] = NEURIPS_COLORS_EXPERIMENT

NEURIPS_ORDER: List[str] = [
    "random",
    "residual",
    "novelty",
]


# -----------------------------------------------------------------------
# Soft-reweighting palette (score reweighting vs hard selection figures)
# -----------------------------------------------------------------------
# Single definition shared by scripts/run_reweight_sweep.py and all
# scripts/plot_reweight_*.py scripts. Keys are the reweighting rules.
COLORS: Dict[str, str] = {
    "novelty":  "#0072B2",
    "residual": "#D55E00",
    "uniform":  "#7F7F7F",
}

# Rule ids ARE the score names in src/scores.py since 2026-09-19, so no
# translation table is needed any more (uniform has no score: w == 1).
#
# LEGACY: an earlier results file (exp1_sweep.csv, not shipped) stores the
# old ids in its `method` column. Anything reading that file must map through
# this; new files never need it.
# Iteration order for the two score rules. This preserves the order the old
# RULE_SCORE dict had, because it sets row order in the sweep CSVs.
SCORE_RULES: Tuple[str, ...] = ("novelty", "residual")

LEGACY_EXP1_METHOD: Dict[str, str] = {
    "novelty":  "score_c_norm",
    "residual": "score_a_norm",
    "random":   "random",
}

RULE_LABEL: Dict[str, str] = {
    "novelty":  "Novelty",
    "residual": "Residual",
    "uniform":  "Uniform",
}


# -----------------------------------------------------------------------
# Small lookups
# -----------------------------------------------------------------------

def method_color(method_id: str) -> str:
    """Return the hex color for an internal method id (e.g. 'residual')."""
    display = METHOD_DISPLAY.get(method_id, method_id)
    if display not in METHOD_COLORS:
        raise KeyError(
            f"No color registered for method '{method_id}' (display='{display}'). "
            f"Registered methods: {list(METHOD_COLORS)}"
        )
    return METHOD_COLORS[display]


def method_label(method_id: str) -> str:
    """Return the human-readable display name for an internal method id."""
    return METHOD_DISPLAY.get(method_id, method_id)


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


# -----------------------------------------------------------------------
# Small figure helpers
# -----------------------------------------------------------------------

def add_zero_line(ax: Axes, **kwargs) -> None:
    """Draw a horizontal reference line at y=0 behind the data."""
    defaults = dict(color="black", linewidth=0.8, alpha=0.4, zorder=0)
    defaults.update(kwargs)
    ax.axhline(0, **defaults)


def legend_outside(
    fig: Figure,
    handles: Iterable,
    labels: Iterable[str],
    location: str = "top",
) -> None:
    """Place a single figure-level legend above or right of the axes.

    Args:
        fig: matplotlib Figure.
        handles: iterable of legend handles.
        labels:  iterable of label strings (same length as handles).
        location: "top" (above axes) or "right" (beside axes).
    """
    handles = list(handles)
    labels = list(labels)
    if location == "top":
        fig.legend(
            handles, labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.00),
            ncol=min(len(labels), 6),
            frameon=False,
        )
    elif location == "right":
        fig.legend(
            handles, labels,
            loc="center left",
            bbox_to_anchor=(1.00, 0.5),
            frameon=False,
        )
    else:
        raise ValueError(f"Unknown legend location: {location!r}")


def savefig_pdf(fig: Figure, path: str) -> None:
    """Ensure parent dir exists, then save as PDF with tight bounding box."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    print(f"  wrote {path}")
    plt.close(fig)


# -----------------------------------------------------------------------
# Superclass label shortening (for heatmap tick labels)
# -----------------------------------------------------------------------

def shorten_superclass(name: str) -> str:
    """Turn a CIFAR-100 superclass id into a compact, human-readable label.

    Underscores become spaces, and common long tokens are abbreviated so
    the name fits a heatmap tick without rotation clipping.
    """
    s = name.replace("_", " ")
    for a, b in [
        ("large ", "lg "),
        ("small ", "sm "),
        ("household ", "hh "),
        ("electrical devices", "elec dev"),
        ("man-made outdoor things", "outdoor things"),
        ("natural outdoor scenes", "outdoor scenes"),
        ("omnivores and herbivores", "omni/herb"),
        ("non-insect invertebrates", "non-ins invert"),
        ("fruit and vegetables", "fruit & veg"),
        ("food containers", "food cont"),
        ("medium mammals", "med mammals"),
        ("aquatic mammals", "aq mammals"),
    ]:
        s = s.replace(a, b)
    return s


# -----------------------------------------------------------------------
# Heatmap: corrected rho_a for all superclass pairs
# -----------------------------------------------------------------------

def plot_rho_a_heatmap(
    rho_matrix: np.ndarray,
    superclass_names: List[str],
    out_path: str,
    threshold: float = 0.3,
) -> None:
    """Heatmap of corrected rho_a for all superclass pairs.

    Hierarchically clusters the matrix (optimal leaf ordering under
    average linkage) so structurally similar superclasses sit near
    each other. The diagonal is masked because rho_a with self is
    trivially 1 and not informative.

    Args:
        rho_matrix: [n, n] symmetric matrix of corrected rho_a values.
            Diagonal is ignored (it can be any value; the function
            fills it with 0 in distance space before clustering).
        superclass_names: length-n list of CIFAR-100 superclass ids.
        out_path: PDF output path. The parent directory is created
            automatically by savefig_pdf.
        threshold: the canonical-correlation cutoff used when computing
            the corrected rho_a. Written into the title so the figure
            is self-documenting.
    """
    from scipy.cluster.hierarchy import linkage, dendrogram, optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    n = len(superclass_names)
    assert rho_matrix.shape == (n, n), (
        f"rho_matrix shape {rho_matrix.shape} != ({n}, {n})"
    )

    # -- 1. Hierarchical clustering on distance = 1 - similarity --
    dist = 1.0 - rho_matrix
    np.fill_diagonal(dist, 0.0)
    # Symmetrize and clip tiny negatives from numerical noise.
    dist = 0.5 * (dist + dist.T)
    dist = np.clip(dist, 0.0, None)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    Z = optimal_leaf_ordering(Z, condensed)
    order = dendrogram(Z, no_plot=True)["leaves"]

    rho_ordered = rho_matrix[np.ix_(order, order)]
    ordered_names = [superclass_names[i] for i in order]
    short_names = [shorten_superclass(s) for s in ordered_names]

    # -- 2. Mask diagonal (rho_a with self = 1, not informative) --
    rho_plot = rho_ordered.copy().astype(float)
    np.fill_diagonal(rho_plot, np.nan)

    # -- 3. Draw --
    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="white")
    vmin = float(np.nanmin(rho_plot))
    vmax = float(np.nanmax(rho_plot))
    im = ax.imshow(rho_plot, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)

    # Annotate off-diagonal cells with the rho_a value; use white text
    # on the darker-colored (higher-value) cells and black text on light.
    text_threshold = vmin + 0.6 * (vmax - vmin)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            val = rho_plot[i, j]
            color = "white" if val > text_threshold else "black"
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                fontsize=5.5, color=color,
            )

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(r"corrected $\rho_a$ (representation overlap)", fontsize=11)
    ax.set_title(
        r"Feature correlation $\rho_a$ between all superclass pairs"
        "\n"
        f"DINO ViT-B/16, PCA k=50; "
        r"$\rho_a$ = mean canonical corr above "
        f"threshold {threshold:g} "
        r"(same threshold defines $\alpha$); "
        "hierarchically clustered",
        fontsize=12,
    )
    fig.tight_layout()
    savefig_pdf(fig, out_path)
