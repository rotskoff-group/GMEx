"""scripts/postprocess/toys_schematic.py

Draw schematic figure with main four-state toy process.
This script takes about 30 s to run.
"""

from typing import TypedDict

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from scipy.stats import t as student
from toys_common import (
    ToySummary,
    aligned_cycle_bounds,
    draw_cycle,
    fit_cycle_bounds,
    load_toy_summary,
    plot_error_curves,
    plot_operator_panels,
    top_ytick_y,
    trace_reference_bounds,
    ylabel_x,
)
from utils import (
    apply_plot_style,
    artist_bbox_in_figure,
    bbox_center,
    draw_optimization_schematic,
    style_axes,
)

from gmex.utils import get_data_dir, get_results_dir

### CONFIGURATIONS ###
N_STEPS = [int(1e2), int(1e3), int(1e4), int(1e5), int(1e6)]
N_LAGS_TRUNC = 3
CI_PCT = 0.95
N_REPS = 10

DATA_DIR = get_data_dir() / "toys_original"
RES_DIR = get_results_dir() / "toys_original"
SCHEME_FN = "schematic.pdf"


class CompactDiagramArtists(TypedDict):
    """Artists and coordinates retained for diagram layout passes."""

    dot_x: np.ndarray
    dot_y: np.ndarray
    scatter_artists: list[PathCollection]
    line_artists: list[tuple[Line2D, int, int, int]]
    box: Rectangle
    time_arrow: FancyArrowPatch
    time_label: Text
    k_label: Text
    bottom_labels: list[Text]


def _draw_compact_diagrams(ax: Axes) -> CompactDiagramArtists:
    """Draw Feynman diagrams in compact schematic panel.

    Parameter
    ---------
    ax : matplotlib.axes.Axes
        Axes receiving diagrams.

    Returns
    -------
    artists : CompactDiagramArtists
        Coordinates and artists used by subsequent layout adjustments.
    """
    dot_x = np.array([0.0, 1.25, 2.50])
    kernel_terms = [
        (3, True, True),  # o-o-o
        (2, False, True),  # o o-o
        (1, False, False),  # o o o
        (0, True, False),  # o-o o
    ]

    scatter_artists: list[PathCollection] = []
    line_artists: list[tuple[Line2D, int, int, int]] = []
    for dot_y, c01, c12 in kernel_terms:
        scatter_artists.append(
            ax.scatter(dot_x, [dot_y] * 3, s=8, color="black", zorder=3, clip_on=False)
        )
        if c01:
            (line,) = ax.plot(
                [dot_x[0], dot_x[1]],
                [dot_y, dot_y],
                color="black",
                lw=0.5,
                clip_on=False,
            )
            line_artists.append((line, 0, 1, dot_y))
        if c12:
            (line,) = ax.plot(
                [dot_x[1], dot_x[2]],
                [dot_y, dot_y],
                color="black",
                lw=0.5,
                clip_on=False,
            )
            line_artists.append((line, 1, 2, dot_y))

    box = Rectangle(
        (dot_x[1] - 0.30, 0.75),
        dot_x[2] - dot_x[1] + 0.55,
        1.5,
        fill=False,
        edgecolor="black",
        linewidth=0.5,
        linestyle=":",
        zorder=1,
        clip_on=False,
    )
    ax.add_patch(box)
    time_arrow = FancyArrowPatch(
        (dot_x[-1] + 0.25, 4.0),
        (dot_x[0] - 0.25, 4.0),
        arrowstyle="->",
        mutation_scale=6,
        linewidth=0.5,
        color="black",
    )
    ax.add_patch(time_arrow)

    time_label = ax.text(
        dot_x.mean(), 4 + 1 / 6, "Time", fontsize=8, ha="center", va="bottom"
    )
    k_label = ax.text(
        (dot_x[1] + dot_x[2]) / 2,
        1.50,
        r"$K^{(1)}$",
        fontsize=8,
        ha="center",
        va="center",
    )
    bottom_labels = [
        ax.text(
            (dot_x[0] + dot_x[1]) / 2,
            -1 / 3,
            r"$U^{(2)}$",
            fontsize=8,
            ha="center",
            va="top",
        ),
        ax.text(dot_x[2], -1 / 3, r"$K^{(0)}$", fontsize=8, ha="center", va="top"),
    ]

    ax.set_xlim(-0.15, 3.55)
    ax.set_ylim(-0.45, 4.35)
    ax.set_aspect("auto")
    ax.axis("off")
    return {
        "dot_x": dot_x,
        "dot_y": np.array([3.0, 2.0, 1.0, 0.0]),
        "scatter_artists": scatter_artists,
        "line_artists": line_artists,
        "box": box,
        "time_arrow": time_arrow,
        "time_label": time_label,
        "k_label": k_label,
        "bottom_labels": bottom_labels,
    }


def _update_compact_diagram_xcoords(
    diagram_artists: CompactDiagramArtists, dot_x: np.ndarray
) -> None:
    """Update diagram x-coordinates while fixing text style.

    Parameters
    ----------
    diagram_artists : CompactDiagramArtists
        Diagram artists with current coordinates.
    dot_x : numpy.ndarray
        New positions of three columns in data coordinates.
    """
    diagram_artists["dot_x"] = dot_x
    dot_y = diagram_artists.get("dot_y", np.array([3.0, 2.0, 1.0, 0.0]))
    old_dot_y_to_idx = {3: 0, 2: 1, 1: 2, 0: 3}
    for scatter, row_y in zip(diagram_artists["scatter_artists"], dot_y):
        scatter.set_offsets(np.column_stack([dot_x, np.full(3, row_y)]))
    for line, left_idx, right_idx, old_row_y in diagram_artists["line_artists"]:
        row_y = dot_y[old_dot_y_to_idx[old_row_y]]
        line.set_data([dot_x[left_idx], dot_x[right_idx]], [row_y, row_y])

    box = diagram_artists["box"]
    box_x_pad = 0.28
    box.set_x(dot_x[1] - box_x_pad)
    box.set_width(dot_x[2] - dot_x[1] + 2 * box_x_pad)
    k_label_y = diagram_artists["k_label"].get_position()[1]
    diagram_artists["k_label"].set_position(((dot_x[1] + dot_x[2]) / 2, k_label_y))
    time_y = diagram_artists["time_label"].get_position()[1]
    diagram_artists["time_label"].set_position((dot_x.mean(), time_y))
    bottom_label_y0 = diagram_artists["bottom_labels"][0].get_position()[1]
    diagram_artists["bottom_labels"][0].set_position(
        ((dot_x[0] + dot_x[1]) / 2, bottom_label_y0)
    )


def _update_compact_diagram_ycoords(
    diagram_artists: CompactDiagramArtists, dot_y: np.ndarray
) -> None:
    """Update diagram y-coordinates with equal row spacing.

    Parameters
    ----------
    diagram_artists : CompactDiagramArtists
        Diagram artists with current coordinates.
    dot_y : numpy.ndarray
        New positions of four rows in data coordinates.
    """
    diagram_artists["dot_y"] = dot_y
    dot_x = diagram_artists["dot_x"]
    old_dot_y_to_idx = {3: 0, 2: 1, 1: 2, 0: 3}
    for scatter, row_y in zip(diagram_artists["scatter_artists"], dot_y):
        scatter.set_offsets(np.column_stack([dot_x, np.full(3, row_y)]))
    for line, left_idx, right_idx, old_row_y in diagram_artists["line_artists"]:
        row_y = dot_y[old_dot_y_to_idx[old_row_y]]
        line.set_data([dot_x[left_idx], dot_x[right_idx]], [row_y, row_y])

    row_spacing = dot_y[0] - dot_y[1]
    box = diagram_artists["box"]
    box_y_pad = 0.40 * row_spacing
    box.set_y(dot_y[2] - box_y_pad)
    box.set_height(dot_y[1] - dot_y[2] + 2 * box_y_pad)
    diagram_artists["k_label"].set_position(
        ((dot_x[1] + dot_x[2]) / 2, (dot_y[1] + dot_y[2]) / 2)
    )

    arrow_y = dot_y[0] + row_spacing
    time_x = diagram_artists["time_label"].get_position()[0]
    diagram_artists["time_label"].set_position((time_x, arrow_y + 1 / 6))
    diagram_artists["time_arrow"].set_positions(
        (dot_x[-1] + 0.25, arrow_y), (dot_x[0] - 0.25, arrow_y)
    )


def _match_compact_diagram_arrow_to_time_label(
    ax: Axes, diagram_artists: CompactDiagramArtists
) -> None:
    """Scale top diagram arrow to rendered `"Time"` label width.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes containing diagrams.
    diagram_artists : CompactDiagramArtists
        Diagram artists after layout draw.
    """
    time_bbox = diagram_artists["time_label"].get_window_extent()
    x0_data = ax.transData.inverted().transform((time_bbox.x0, time_bbox.y0))[0]
    x1_data = ax.transData.inverted().transform((time_bbox.x1, time_bbox.y1))[0]
    time_x, time_y = diagram_artists["time_label"].get_position()
    arrow_y = time_y - 1 / 6
    half_width = 0.68 * (x1_data - x0_data)
    diagram_artists["time_arrow"].set_positions(
        (time_x + half_width, arrow_y), (time_x - half_width, arrow_y)
    )


def _data_dx_from_fig_dx(fig: Figure, ax: Axes, dx_fig: float) -> float:
    """Convert horizontal figure-coordinate offset to data coordinates.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing axes.
    ax : matplotlib.axes.Axes
        Axes defining data coordinates.
    dx_fig : float
        Horizontal offset in figure coordinates.

    Returns
    -------
    dx_data : float
        Horizontal offset in data coordinates.
    """
    inv_fig = fig.transFigure.inverted()
    x0_fig = inv_fig.transform(ax.transData.transform((0, 0)))[0]
    x1_fig = inv_fig.transform(ax.transData.transform((1, 0)))[0]
    return dx_fig / (x1_fig - x0_fig)


def _align_axes_text_right_to_fig_x(
    fig: Figure, ax: Axes, text: Text, target_x: float
) -> None:
    """Align measured right edge of text to specified figure x-position.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure drawn before text measurement.
    ax : matplotlib.axes.Axes
        Axes defining text's data coordinates.
    text : matplotlib.text.Text
        Text artist to reposition.
    target_x : float
        Desired right edge in figure coordinates.
    """
    inv_fig = fig.transFigure.inverted()
    bbox = text.get_window_extent().transformed(inv_fig)
    text_x, text_y = text.get_position()
    text.set_position(
        (text_x + _data_dx_from_fig_dx(fig, ax, target_x - bbox.x1), text_y)
    )


def _layout_compact_diagram(
    fig: Figure,
    ax: Axes,
    artists: CompactDiagramArtists,
    row_label_x: float,
    right_edge: float,
    macrostate_label: Text,
) -> None:
    """Measure diagram labels, calculate coordinates, and place.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing diagram and trajectory panels.
    ax : matplotlib.axes.Axes
        Diagram axes after outer bounds have been set.
    artists : CompactDiagramArtists
        Diagram artists rows and columns of which will be positioned.
    row_label_x : float
        Left edge of row labels in figure coordinates.
    right_edge : float
        Right edge of kernel label in figure coordinates.
    macrostate_label : matplotlib.text.Text
        Trajectory label initial extent of which anchors top diagram row.
        Final center aligns with second row.
    """
    inv_fig = fig.transFigure.inverted()
    row_labels = []
    for row_y, label in [(3, r"$U^{(3)}$"), (2, r"$U^{(1)}$"), (1, r"$U^{(1)}$")]:
        y = inv_fig.transform(ax.transData.transform((0, row_y)))[1]
        row_labels.append(
            fig.text(row_label_x, y, label, fontsize=8, ha="left", va="center")
        )

    fig.draw_without_rendering()
    row_bounds = [artist_bbox_in_figure(fig, label) for label in row_labels]
    macrostate_bounds = artist_bbox_in_figure(fig, macrostate_label)
    target_top_y = macrostate_bounds.y1 - 0.5 * row_bounds[0].height - 0.008
    top_y = ax.transData.inverted().transform(
        fig.transFigure.transform((0, target_top_y))
    )[1]
    arrow_y = artists["time_label"].get_position()[1] - 1 / 6
    row_spacing = arrow_y - top_y
    dot_y = artists["dot_y"]
    if row_spacing > 0:
        dot_y = top_y - row_spacing * np.arange(4)

    for label, bounds, y in zip(row_labels, row_bounds, dot_y[:3]):
        x = label.get_position()[0] + row_label_x - bounds.x0
        figure_y = inv_fig.transform(ax.transData.transform((0, y)))[1]
        label.set_position((x, figure_y))
    row_label_right = max(artist_bbox_in_figure(fig, label).x1 for label in row_labels)

    k0_label = artists["bottom_labels"][1]
    _align_axes_text_right_to_fig_x(fig, ax, k0_label, right_edge)
    k0_bounds = artist_bbox_in_figure(fig, k0_label)
    left_x = row_label_right + 0.020
    right_x = bbox_center(k0_bounds)[0]
    dot_x = artists["dot_x"].copy()
    dot_x[0] = ax.transData.inverted().transform(
        fig.transFigure.transform((left_x, 0))
    )[0]
    dot_x[2] = ax.transData.inverted().transform(
        fig.transFigure.transform((right_x, 0))
    )[0]
    dot_x[1] = dot_x[0] + 0.52 * (dot_x[2] - dot_x[0])

    if row_spacing > 0:
        _update_compact_diagram_ycoords(artists, dot_y)
    _update_compact_diagram_xcoords(artists, dot_x)
    macrostate_y = inv_fig.transform(ax.transData.transform((0, dot_y[1])))[1]
    macrostate_label.set_position((macrostate_label.get_position()[0], macrostate_y))
    fig.draw_without_rendering()
    _match_compact_diagram_arrow_to_time_label(ax, artists)


def make_figure(
    summary: ToySummary,
    n_steps: list[int],
    n_lags_trunc: int,
    ci_pct: float,
    n_reps: int,
) -> Figure:
    """Draw toy schematic.

    Parameters
    ----------
    summary : ToySummary
        Reference operators, trajectory excerpt, and replicate error summaries.
    n_steps : list[int]
        Observation lengths corresponding to columns of error arrays.
    n_lags_trunc : int
        Lag cutoff used in operator panels.
    ci_pct : float
        Confidence level for error bars.
    n_reps : int
        Number of replicates used to estimate each error curve.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure with measured panel alignments applied.
    """
    ci_multiplier = -student.ppf(0.5 - ci_pct / 2.0, n_reps - 1).item()
    trace = summary["trace"]
    nmacro = summary["nmacro"]
    err_U_means = summary["err_U_means"]
    err_U_stderrs = summary["err_U_stderrs"]
    err_G_means = summary["err_G_means"]
    err_G_stderrs = summary["err_G_stderrs"]
    err_K_means = summary["err_K_means"]
    err_K_stderrs = summary["err_K_stderrs"]

    ### SCHEMATIC ###
    fig = plt.figure(figsize=(6, 7))
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1])

    top_column_wspace = 0.3
    middle_column_wspace = 0.6
    bottom_column_wspace = 0.6
    gs_top = gs[0].subgridspec(
        1, 2, width_ratios=[1.25, 2.05], wspace=top_column_wspace
    )
    gs_middle = gs[1].subgridspec(
        1, 3, width_ratios=[10, 9, 10], wspace=middle_column_wspace
    )
    gs_bottom = gs[3].subgridspec(
        1, 3, width_ratios=[1, 1, 1], wspace=bottom_column_wspace
    )

    ax_top_left = fig.add_subplot(gs_top[0, 0])
    ax_top_right = fig.add_subplot(gs_top[0, 1])
    ax_middle_left = fig.add_subplot(gs_middle[0, 0])
    ax_middle_center = fig.add_subplot(gs_middle[0, 1])
    ax_middle_right = fig.add_subplot(gs_middle[0, 2], sharey=ax_middle_left)
    ax_center = fig.add_subplot(gs[2])
    ax_bottom_left = fig.add_subplot(gs_bottom[0, 0])
    ax_bottom_center = fig.add_subplot(gs_bottom[0, 1], sharey=ax_bottom_left)
    ax_bottom_right = fig.add_subplot(gs_bottom[0, 2], sharey=ax_bottom_left)

    axes = [
        ax_top_left,
        ax_top_right,
        ax_middle_left,
        ax_middle_center,
        ax_middle_right,
        ax_center,
        ax_bottom_left,
        ax_bottom_center,
        ax_bottom_right,
    ]
    style_axes(axes, tick_size=8, spine_width=0.6)
    fig.subplots_adjust(hspace=0.5)

    ### Cycle diagram ###
    cycle = draw_cycle(
        ax_top_left,
        ("1", r"$1/4$", r"$1/4$", r"$1/4$"),
        (r"$1/8$", r"$1/8$", r"$1/8$", r"$1/2$"),
    )
    top_outer_rate_label = cycle.top_rate_label
    side_length = cycle.side_length
    outer_offset = cycle.outer_offset
    outer_trim = cycle.outer_trim

    ### Trajectory excerpt ###
    trace_window = np.arange(0, 101)
    ax_top_right.plot(trace_window, np.asarray(trace)[trace_window], c="k")
    ax_top_right.set_xlim(trace_window[0], trace_window[-1])
    ax_top_right.set_xlabel("Time", fontsize=8)
    ax_top_right.set_xticks(np.arange(0, 101, 25))
    ax_top_right.set_yticks(np.arange(nmacro))
    ax_top_right.yaxis.tick_right()
    ax_top_right.set_yticklabels([r"$\mu_1$", r"$\mu_2$", r"$\{\mu_3,\mu_4\}$"])

    ### Measure reference geometry and place the top row ###
    plot_operator_panels(
        (ax_middle_left, ax_middle_center, ax_middle_right), summary, n_lags_trunc - 1
    )
    fig.draw_without_rendering()
    inv_fig = fig.transFigure.inverted()
    fitted_cycle_bounds = fit_cycle_bounds(fig, ax_top_left, ax_top_right, cycle)
    trace_bounds = ax_top_right.get_position()
    trace_tick_right = max(
        artist_bbox_in_figure(fig, label).x1
        for label in ax_top_right.get_yticklabels()
        if label.get_visible()
    )
    right_axes_edge = ax_bottom_right.get_position().x1
    # The optimization panel uses this wider reference box, independently of
    # the final trace panel's position above the memory-kernel curves.
    optimization_reference_bounds = trace_reference_bounds(
        fitted_cycle_bounds,
        trace_bounds,
        trace_tick_right,
        right_axes_edge,
        top_column_wspace,
    )
    cycle_bounds = aligned_cycle_bounds(
        fig, ax_top_left, cycle, fitted_cycle_bounds, ax_middle_left
    )
    ax_top_left.set_position(cycle_bounds)
    middle_center_tick_bboxes = [
        ticklabel.get_window_extent().transformed(inv_fig)
        for ticklabel in ax_middle_center.get_yticklabels()
        if ticklabel.get_visible()
    ]
    trace_pos = ax_top_right.get_position()
    trace_x0 = min(bbox.x0 for bbox in middle_center_tick_bboxes) + 0.006
    diagram_x0 = ax_middle_right.get_position().x0
    diagram_x1 = ax_middle_right.get_position().x1
    trace_x1 = ax_middle_center.get_position().x1
    ax_top_right.set_position(
        (trace_x0, trace_pos.y0, trace_x1 - trace_x0, trace_pos.height)
    )
    fig.draw_without_rendering()
    top_right_ticklabel_right = max(
        ticklabel.get_window_extent().transformed(inv_fig).x1
        for ticklabel in ax_top_right.get_yticklabels()
        if ticklabel.get_visible()
    )
    right_axes_edge = ax_bottom_right.get_position().x1
    top_right_pos = ax_top_right.get_position()
    diagram_width = diagram_x1 - diagram_x0
    ax_top_right.set_xticks(np.arange(0, 101, 25))
    ax_top_diagram = fig.add_axes(
        (diagram_x0, top_right_pos.y0, diagram_width, top_right_pos.height)
    )
    diagram_artists = _draw_compact_diagrams(ax_top_diagram)
    fig.draw_without_rendering()
    trace_xlabel_bbox = ax_top_right.xaxis.label.get_window_extent().transformed(
        inv_fig
    )
    trace_xlabel_y = (trace_xlabel_bbox.y0 + trace_xlabel_bbox.y1) / 2
    panel_a_y_for_diagram = (
        top_outer_rate_label.get_window_extent().transformed(inv_fig).y0
        + top_outer_rate_label.get_window_extent().transformed(inv_fig).y1
    ) / 2
    diagram_pos = ax_top_diagram.get_position()
    diagram_bottom_label_y = np.mean(
        [
            (
                label.get_window_extent().transformed(inv_fig).y0
                + label.get_window_extent().transformed(inv_fig).y1
            )
            / 2
            for label in diagram_artists["bottom_labels"]
        ]
    )
    diagram_time_label_bbox = (
        diagram_artists["time_label"].get_window_extent().transformed(inv_fig)
    )
    diagram_time_label_y = (diagram_time_label_bbox.y0 + diagram_time_label_bbox.y1) / 2
    bottom_label_rel_y = (diagram_bottom_label_y - diagram_pos.y0) / diagram_pos.height
    time_label_rel_y = (diagram_time_label_y - diagram_pos.y0) / diagram_pos.height
    diagram_height = (panel_a_y_for_diagram - trace_xlabel_y) / (
        time_label_rel_y - bottom_label_rel_y
    )
    diagram_y0 = trace_xlabel_y - bottom_label_rel_y * diagram_height
    ax_top_diagram.set_position(
        (diagram_pos.x0, diagram_y0, diagram_pos.width, diagram_height)
    )

    fig.draw_without_rendering()
    trace_tick_bboxes = [
        ticklabel.get_window_extent().transformed(inv_fig)
        for ticklabel in ax_top_right.get_yticklabels()
        if ticklabel.get_visible()
    ]
    longest_trace_tick_bbox = max(trace_tick_bboxes, key=lambda bbox: bbox.x1 - bbox.x0)
    trace_pos = ax_top_right.get_position()
    macrostate_ylabel = fig.text(
        longest_trace_tick_bbox.x1 - 0.021,
        trace_pos.y0 + 0.42 * trace_pos.height,
        "Macrostate",
        fontsize=8,
        ha="center",
        va="center",
        rotation=270,
        rotation_mode="anchor",
    )

    ### Optimization schematic ###
    ax_center.axis("off")
    fig.draw_without_rendering()
    inv_fig = fig.transFigure.inverted()
    cycle_bbox = ax_top_left.get_window_extent().transformed(inv_fig)
    center_bbox = ax_center.get_window_extent().transformed(inv_fig)
    fig_width, fig_height = fig.get_size_inches()
    heptagon_center = (
        (cycle_bbox.x0 + cycle_bbox.x1) / 2,
        center_bbox.y0 + 0.22 * (center_bbox.y1 - center_bbox.y0),
    )
    harpoon_start = ax_top_left.transData.transform(
        (outer_trim, side_length + outer_offset)
    )
    harpoon_end = ax_top_left.transData.transform(
        (side_length - outer_trim, side_length + outer_offset)
    )
    harpoon_length = np.linalg.norm(harpoon_end - harpoon_start) / fig.dpi
    heptagon_radius = 0.75 * harpoon_length / (2 * np.sin(np.pi / 7))
    heptagon_angles = np.pi / 2 + 2 * np.pi * np.arange(7) / 7
    heptagon_x_offsets = heptagon_radius * np.cos(heptagon_angles) / fig_width
    heptagon_y_offsets = heptagon_radius * np.sin(heptagon_angles) / fig_height
    heptagon_label_gap = 0.018
    heptagon_label = fig.text(
        heptagon_center[0],
        heptagon_center[1],
        r"$T_{\hat{\Pi}\to\hat{\Pi}}\subsetneq\mathbb{R}^{3\times 3}$",
        fontsize=8,
        ha="center",
        va="center",
    )
    fig.draw_without_rendering()
    label_bbox = heptagon_label.get_window_extent().transformed(inv_fig)
    label_height = label_bbox.y1 - label_bbox.y0
    middle_xlabel_bbox = ax_middle_left.xaxis.label.get_window_extent().transformed(
        inv_fig
    )
    heptagon_center = (
        heptagon_center[0] - 0.035,
        (
            middle_xlabel_bbox.y0
            + ax_bottom_left.get_position().y1
            - heptagon_y_offsets.max()
            - heptagon_y_offsets.min()
            - heptagon_label_gap
            - label_height
        )
        / 2,
    )
    heptagon_label_y = (
        heptagon_center[1]
        + heptagon_y_offsets.max()
        + heptagon_label_gap
        + label_height / 2
    )
    heptagon_label.set_position((heptagon_center[0], heptagon_label_y))
    heptagon_vertices = np.column_stack(
        [
            heptagon_center[0] + heptagon_x_offsets,
            heptagon_center[1] + heptagon_y_offsets,
        ]
    )
    heptagon_bottom = heptagon_vertices[:, 1].min()
    ellipse_x0 = optimization_reference_bounds.x0
    ellipse_x1 = optimization_reference_bounds.x1
    page_right_edge = max(right_axes_edge, top_right_ticklabel_right)
    ellipse_x1 += 0.5 * (page_right_edge - ellipse_x1)
    ellipse_width = ellipse_x1 - ellipse_x0
    gradient_x = (ax_middle_right.get_position().x0 - ellipse_x0) / ellipse_width
    ellipse_x1 = ax_middle_right.get_position().x1
    ellipse_x0 = ellipse_x1 - ellipse_width
    ellipse_height = heptagon_center[1] - heptagon_bottom
    ellipse_y0 = heptagon_bottom
    draw_optimization_schematic(
        fig,
        heptagon_vertices,
        heptagon_label_y,
        Bbox.from_bounds(ellipse_x0, ellipse_y0, ellipse_width, ellipse_height),
        gradient_x,
    )

    ### Estimation errors ###
    ax_bottom_left.set_xscale("log")
    plot_error_curves(
        ax_bottom_left,
        n_steps,
        err_U_means,
        err_U_stderrs,
        ci_multiplier,
        "C1",
        ("$n=1$ (0.95 CI)", "$n=2$ (0.95 CI)", "$n=3$ (0.95 CI)"),
    )
    ax_bottom_left.set_xlim(n_steps[0], n_steps[-1])
    ax_bottom_left.set_xticks(n_steps)
    ax_bottom_left.set_xlabel(r"Observation time $N\tau$", fontsize=8)
    ax_bottom_left.set_ylabel(r"$\|\hat{U}^{(n)}-U^{(n)}\|_2$", fontsize=8)
    ax_bottom_left.legend(fontsize=6, handlelength=1.0)

    ax_bottom_center.set_xscale("log")
    plot_error_curves(
        ax_bottom_center,
        n_steps,
        err_K_means,
        err_K_stderrs,
        ci_multiplier,
        "C0",
        ("$n=0$ (0.95 CI)", "$n=1$ (0.95 CI)", "$n=2$ (0.95 CI)"),
    )
    ax_bottom_center.set_xlim(n_steps[0], n_steps[-1])
    ax_bottom_center.set_ylim(0.0, 1.0)
    ax_bottom_center.set_xticks(n_steps)
    ax_bottom_center.set_xlabel(r"Observation time $N\tau$", fontsize=8)
    ax_bottom_center.set_ylabel(r"$\|\hat{K}^{(n)}-K^{(n)}\|_2$", fontsize=8)
    ax_bottom_center.legend(fontsize=6, handlelength=1.0)

    ax_bottom_right.set_xscale("log")
    plot_error_curves(
        ax_bottom_right,
        n_steps,
        err_G_means,
        err_G_stderrs,
        ci_multiplier,
        "C0",
        ("$n=1$ (0.95 CI)", "$n=2$ (0.95 CI)", "$n=3$ (0.95 CI)"),
    )
    ax_bottom_right.set_xlim(n_steps[0], n_steps[-1])
    ax_bottom_right.set_xticks(n_steps)
    ax_bottom_right.set_xlabel(r"Observation time $N\tau$", fontsize=8)
    ax_bottom_right.set_ylabel(r"$\|\hat{G}^{(n)}-G^{(n)}\|_2$", fontsize=8)
    ax_bottom_right.legend(fontsize=6, handlelength=1.0)

    fig.draw_without_rendering()
    inv_fig = fig.transFigure.inverted()

    for bottom_ax, middle_ax in [
        (ax_bottom_left, ax_middle_left),
        (ax_bottom_center, ax_middle_center),
        (ax_bottom_right, ax_middle_right),
    ]:
        bottom_ax.yaxis.set_label_coords(
            ylabel_x(fig, middle_ax),
            bottom_ax.get_position().y0,
            transform=fig.transFigure,
        )
        bottom_ax.yaxis.label.set_horizontalalignment("left")
        bottom_ax.yaxis.label.set_verticalalignment("center")

    ### panel annotations ###
    panel_label_style = {"fontsize": 8, "ha": "center", "va": "center"}

    diagram_row_label_x = ax_middle_right.get_position().x0
    _layout_compact_diagram(
        fig,
        ax_top_diagram,
        diagram_artists,
        diagram_row_label_x,
        ax_middle_right.get_position().x1,
        macrostate_ylabel,
    )

    panel_a_x = ylabel_x(fig, ax_middle_left)
    panel_a_y = bbox_center(
        top_outer_rate_label.get_window_extent().transformed(inv_fig)
    )[1]
    panel_b_x = ylabel_x(fig, ax_middle_center)
    panel_b_y = panel_a_y
    right_panel_label_x = ylabel_x(fig, ax_middle_right)
    panel_c_x = diagram_row_label_x
    panel_c_y = panel_a_y
    panel_d_x = panel_a_x
    panel_d_y = top_ytick_y(fig, ax_middle_left)
    panel_e_x = panel_b_x
    panel_e_y = panel_d_y
    panel_f_x = right_panel_label_x
    panel_f_y = panel_d_y
    panel_g_x = panel_d_x
    panel_g_y = heptagon_label_y
    panel_h_x = panel_d_x
    panel_h_y = top_ytick_y(fig, ax_bottom_left)
    panel_i_x = panel_e_x
    panel_i_y = top_ytick_y(fig, ax_bottom_center)
    panel_j_x = right_panel_label_x
    panel_j_y = top_ytick_y(fig, ax_bottom_right)

    fig.text(panel_a_x, panel_a_y, "(a)", fontdict=panel_label_style)
    fig.text(panel_b_x, panel_b_y, "(b)", fontdict=panel_label_style)
    panel_c_label = fig.text(
        panel_c_x, panel_c_y, "(c)", fontsize=8, ha="left", va="center"
    )
    fig.draw_without_rendering()
    panel_c_bbox = panel_c_label.get_window_extent().transformed(inv_fig)
    panel_c_label.set_position(
        (
            panel_c_label.get_position()[0] + panel_c_x - panel_c_bbox.x0,
            panel_c_label.get_position()[1],
        )
    )
    fig.text(panel_d_x, panel_d_y, "(d)", fontdict=panel_label_style)
    fig.text(panel_e_x, panel_e_y, "(e)", fontdict=panel_label_style)
    fig.text(panel_f_x, panel_f_y, "(f)", fontdict=panel_label_style)
    fig.text(panel_g_x, panel_g_y, "(g)", fontdict=panel_label_style)
    fig.text(panel_h_x, panel_h_y, "(h)", fontdict=panel_label_style)
    fig.text(panel_i_x, panel_i_y, "(i)", fontdict=panel_label_style)
    fig.text(panel_j_x, panel_j_y, "(j)", fontdict=panel_label_style)

    return fig


def main() -> None:
    """Load the schematic toy results and save the figure."""
    apply_plot_style(r"\usepackage{amsfonts,amssymb}")
    summary = load_toy_summary(
        DATA_DIR / "schematic", RES_DIR / "schematic", N_STEPS, N_LAGS_TRUNC, N_REPS
    )
    fig = make_figure(summary, N_STEPS, N_LAGS_TRUNC, CI_PCT, N_REPS)
    fig.savefig(RES_DIR / SCHEME_FN, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
