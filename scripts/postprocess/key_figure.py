"""scripts/postprocess/key_figure.py

Create PRX key figure excluding CFTR ribbon.
"""

### IMPORTS ###
import json

import numpy as np
from CFTR import RES_DIR as CFTR_RES_DIR
from CFTR import SOLVENTX_CURVES_FN
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, Patch
from matplotlib.path import Path as MplPath
from utils import (
    FilledHeadArrow,
    HandlerArrow,
    apply_plot_style,
    plot_curve_band,
    style_axes,
)

from gmex.utils import get_results_dir

### CONFIGURATIONS ###
RES_DIR = get_results_dir()
FIG_FN = "key-figure.pdf"
SPINE_WIDTH = 0.6  # match the toy schematic and benchmark figures


### HELPERS ###
def draw_optimization_landscape(ax: Axes, legend_ax: Axes | None = None) -> None:
    """Draw likelihood landscape with only DKL updates and projections.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Panel receiving gradient ellipse, iterates, and arrows.
    legend_ax : matplotlib.axes.Axes or None, optional
        Axes positioning legend independently, defaulting to `ax`.
    """
    ax.set(xlim=(0, 1), ylim=(0, 1))
    stroke_width = 1.2
    left, bottom, width, height = 0.06, 0.21, 0.88, 0.14
    gradient_x = 0.65
    xx, yy = np.meshgrid(np.linspace(0, 1, 256), np.linspace(0, 1, 256))
    width_px, height_px = width * ax.bbox.width, height * ax.bbox.height
    distance = np.hypot((xx - gradient_x) * width_px, 3.5 * (yy - 0.5) * height_px)
    gradient = np.clip(0.8 * distance / ((1 - gradient_x) * width_px), 0, 0.8)
    image = ax.imshow(
        gradient,
        origin="lower",
        extent=(left, left + width, bottom, bottom + height),
        transform=ax.transAxes,
        cmap="GnBu",
        interpolation="bilinear",
        aspect="auto",
        vmin=0,
        vmax=1,
        zorder=0.5,
    )
    image.set_clip_path(
        Ellipse(
            (left + width / 2, bottom + height / 2),
            width,
            height,
            transform=ax.transAxes,
        )
    )
    center_y = bottom + height / 2
    minimum_x = left + gradient_x * width
    initial_x = left + (1 - gradient_x) * width
    iterate_xs = [
        initial_x,
        minimum_x + (left + width - minimum_x) / 4,
    ]
    dot_width = 0.024
    dot_height = dot_width * ax.bbox.width / ax.bbox.height
    for x in iterate_xs:
        ax.add_patch(
            Ellipse(
                (x, center_y),
                dot_width,
                dot_height,
                transform=ax.transAxes,
                facecolor="none",
                edgecolor="black",
                linewidth=stroke_width,
                zorder=3,
            )
        )
    ax.text(
        minimum_x,
        bottom + 0.4 * height,
        "*",
        transform=ax.transAxes,
        fontsize=22,
        ha="center",
        va="center",
        zorder=3,
    )

    t = np.linspace(0, 1, 100)
    initial = np.array([initial_x, center_y])
    tip = np.array([0.89, 0.52])
    scale = np.array([ax.bbox.width, ax.bbox.height])
    direction = (tip - initial) * scale
    direction /= np.linalg.norm(direction)
    start = initial + dot_width * ax.bbox.width * direction / (2 * scale)
    normal = np.array([-direction[1], direction[0]])
    curve = start + t[:, None] * (tip - start)
    curve += 0.035 * ax.bbox.width * np.sin(2 * np.pi * t)[:, None] * normal / scale
    mirror = FilledHeadArrow(
        path=MplPath(curve),
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=16,
        color="C6",
        linewidth=stroke_width,
        zorder=4,
    )
    ax.add_patch(mirror)
    projection = FancyArrowPatch(
        tuple(curve[int(2 / 3 * (len(curve) - 1))]),
        (iterate_xs[1], center_y),
        transform=ax.transAxes,
        arrowstyle="->",
        mutation_scale=16,
        color="black",
        linewidth=stroke_width,
        connectionstyle="arc3,rad=-0.35",
        shrinkA=0,
        shrinkB=4,
        zorder=4,
    )
    ax.add_patch(projection)

    if legend_ax is None:
        legend_ax = ax
    # Separate legends center each arrow-label pair independently.
    for handle, label, y, color in (
        (mirror, "Mirror update", 0.58, "C6"),
        (projection, "Sinkhorn projection", 0.54, "black"),
    ):
        legend = Legend(
            legend_ax,
            [handle],
            [label],
            loc="upper center",
            bbox_to_anchor=(0.45, y),
            fontsize=18,
            labelcolor=color,
            frameon=False,
            handlelength=1.6,
            handletextpad=0.4,
            borderaxespad=0,
            handler_map={FancyArrowPatch: HandlerArrow()},
        )
        legend_ax.add_artist(legend)


def _draw_solvent_exchange_panel(ax: Axes) -> None:
    """Copy CFTR panel e using saved curves and confidence-band helper.

    Parameter
    ---------
    ax : matplotlib.axes.Axes
        Wide lower inset plotting experiment, MSM, and GME solvent exchange.
    """
    with (CFTR_RES_DIR / SOLVENTX_CURVES_FN).open() as f:
        curves: dict[str, list[float]] = json.load(f)

    handles = []
    labels = []
    for model, time_key, color, label in (
        ("expt", "expt_times", "k", "Experiment"),
        ("msm", "model_times", "C1", "Optimal MSM"),
        ("gme", "model_times", "C0", "Optimal GME"),
    ):
        plot_curve_band(
            ax,
            curves[time_key],
            curves[f"{model}_means"],
            curves[f"{model}_lower"],
            curves[f"{model}_upper"],
            color,
        )
        handles.append(
            (
                Patch(facecolor=color, edgecolor="none", alpha=0.25),
                Line2D([0], [0], color=color, linestyle="-", linewidth=0.5),
            )
        )
        labels.append(f"{label} (0.95 CI)")

    ax.set(
        xlim=(0.0, curves["expt_times"][-1]), ylim=(0.56, 0.84), xticks=[], yticks=[]
    )
    ax.minorticks_off()
    ax.set_xlabel("Time", fontsize=18, labelpad=9)
    ax.set_ylabel("Activation", fontsize=18, labelpad=9)
    ax.legend(
        handles=handles,
        labels=labels,
        loc="upper left",
        fontsize=18,
        frameon=False,
        borderpad=0.2,
        labelspacing=0.15,
        handlelength=1.0,
        handler_map={tuple: HandlerTuple(ndivide=1)},
    )


def make_figure() -> Figure:
    """Create a square frame with CFTR panel e and an upper-right schematic.

    Returns
    -------
    matplotlib.figure.Figure
        Wide solvent-exchange plot across the lower half and an optimization
        schematic at upper right, with room for a protein ribbon at upper left.
    """
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)
    ax.set(xticks=[], yticks=[])
    ax.grid(False, which="both")
    ax.minorticks_off()
    ax.spines[:].set_visible(True)

    solvent_exchange = ax.inset_axes((0.09, 0.08, 0.87, 0.45))
    style_axes((ax, solvent_exchange), spine_width=SPINE_WIDTH)
    _draw_solvent_exchange_panel(solvent_exchange)

    legend_ax = ax.inset_axes((0.25, 0.29, 0.76, 1.15))
    legend_ax.set_axis_off()
    landscape = legend_ax.inset_axes((0.09, 0.07, 0.90, 0.90))
    landscape.set_axis_off()
    draw_optimization_landscape(landscape, legend_ax=legend_ax)
    return fig


if __name__ == "__main__":
    apply_plot_style(r"\usepackage{amsfonts,amssymb}")
    fig = make_figure()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RES_DIR / FIG_FN)
    plt.close(fig)
