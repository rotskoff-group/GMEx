"""scripts/postprocess/utils.py

File discovery and figure utilities shared by postprocessing scripts.
"""

import fnmatch
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from matplotlib import pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox


def matching_paths(directory: Path, pattern: str) -> list[Path]:
    """Find directory entries with names matching shell-style pattern.

    Parameters
    ----------
    directory : Path
        Directory to search without descent into subdirectories.
    pattern : str
        Filename pattern accepted by `fnmatch.fnmatch`.

    Returns
    -------
    list[Path]
        Matching paths in lexicographic order.
    """
    return sorted(
        directory / name
        for name in os.listdir(directory)
        if fnmatch.fnmatch(name, pattern)
    )


def apply_plot_style(latex_preamble: str = r"\usepackage{amsfonts}") -> None:
    """Apply manuscript style if installed.

    Parameter
    ---------
    latex_preamble : str, optional
        LaTeX packages and commands used to render figure text.

    Note
    ----
    Uses `"rotskoff"` style if available.
    """
    try:
        plt.style.use("rotskoff")
        plt.rcParams.update(
            {
                "text.usetex": True,
                "font.family": "CMU",
                "text.latex.preamble": latex_preamble,
            }
        )
    except OSError:
        pass  # defaults to base matplotlib style


def style_axes(
    axes: Iterable[Axes], tick_size: float = 8, spine_width: float = 0.5
) -> None:
    """Set tick-label sizes and spine widths for collection of axes.

    Parameters
    ----------
    axes : iterable of matplotlib.axes.Axes
        Axes to style in iteration order.
    tick_size : float, optional
        Tick-label font size in points.
    spine_width : float, optional
        Spine width in points.
    """
    for ax in axes:
        ax.tick_params(axis="both", which="both", labelsize=tick_size)
        for side in ["right", "top", "left", "bottom"]:
            ax.spines[side].set_linewidth(spine_width)


def artist_bbox_in_figure(fig: Figure, artist: Artist) -> Bbox:
    """Measure artist in figure coordinates without redrawing figure.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure with coordinate system to use.
    artist : matplotlib.artist.Artist
        Artist to measure using current rendered extent.

    Returns
    -------
    matplotlib.transforms.Bbox
        Artist's bounding box in figure coordinates.

    Note
    ----
    Draw figure before calling this function if text extents are to be updated.
    """
    return artist.get_window_extent().transformed(fig.transFigure.inverted())


def bbox_center(bbox: Bbox) -> tuple[float, float]:
    """Find center of bounding box in existing coordinate system.

    Parameter
    ---------
    bbox : matplotlib.transforms.Bbox
        Bounding box to measure.

    Returns
    -------
    tuple[float, float]
        Horizontal and vertical center coordinates.
    """
    return (bbox.x0 + bbox.x1) / 2, (bbox.y0 + bbox.y1) / 2


def legend_unique(ax: Axes, **kwargs: Any) -> None:
    """Draw legend with only first handle for each visible label.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes containing the labeled artists.
    **kwargs
        Additional keyword arguments passed to `Axes.legend`.
    """
    handles, labels = ax.get_legend_handles_labels()
    unique_handles = []
    unique_labels = []
    for handle, label in zip(handles, labels):
        if label.startswith("_") or label in unique_labels:
            continue
        unique_handles.append(handle)
        unique_labels.append(label)
    ax.legend(unique_handles, unique_labels, **kwargs)
