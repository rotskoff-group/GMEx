"""scripts/postprocess/utils.py

File discovery and figure utilities shared by postprocessing scripts.
"""

import fnmatch
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Bbox, Transform
from numpy.typing import NDArray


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


def _add_filled_arrowhead(
    fig: Figure,
    tip: np.ndarray,
    direction: np.ndarray,
    color: str = "k",
    zorder: float = 4,
    head_length: float = 0.06,
    head_width: float = 0.055,
) -> np.ndarray:
    """Add filled arrowhead with dimensions in inches.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure receiving arrowhead.
    tip : numpy.ndarray
        Tip position in figure coordinates.
    direction : numpy.ndarray
        Arrow direction in figure coordinates.
    color : str, optional
        Fill and edge color.
    zorder : float, optional
        Drawing order of arrowhead.
    head_length : float, optional
        Arrowhead length in inches.
    head_width : float, optional
        Arrowhead width in inches.

    Returns
    -------
    base : numpy.ndarray
        Center of arrowhead base in figure coordinates.
    """
    fig_size = np.array(fig.get_size_inches())
    tip_in = np.array(tip) * fig_size
    direction_in = np.array(direction) * fig_size
    direction_in = direction_in / np.linalg.norm(direction_in)
    normal_in = np.array([-direction_in[1], direction_in[0]])
    base_in = tip_in - head_length * direction_in
    vertices = (
        np.vstack(
            [
                tip_in,
                base_in + 0.5 * head_width * normal_in,
                base_in - 0.5 * head_width * normal_in,
            ]
        )
        / fig_size
    )
    fig.patches.append(
        Polygon(
            vertices,
            closed=True,
            transform=fig.transFigure,
            facecolor=color,
            edgecolor=color,
            linewidth=0,
            zorder=zorder,
            clip_on=False,
        )
    )
    return base_in / fig_size


class _FilledHeadArrow(FancyArrowPatch):
    """Identify legend arrows rendered with custom filled head."""


class _HandlerArrow(HandlerBase):
    """Draw right-pointing arrows in legend handles."""

    def create_artists(
        self,
        legend: Legend,
        orig_handle: Artist,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
        trans: Transform,
    ) -> list[Artist]:
        """Create shaft and head used for legend arrow.

        Parameters
        ----------
        legend : matplotlib.legend.Legend
            Legend requesting artists.
        orig_handle : matplotlib.artist.Artist
            Arrow supplied by legend's FancyArrowPatch handler mapping.
        xdescent, ydescent : float
            Handle-box offsets.
        width, height : float
            Handle-box dimensions.
        fontsize : float
            Legend font size used to scale standard arrowheads.
        trans : matplotlib.transforms.Transform
            Transform from handle-box coordinates to display coordinates.

        Returns
        -------
        artists : list[matplotlib.artist.Artist]
            Artists representing arrow.
        """
        orig_handle = cast(FancyArrowPatch, orig_handle)
        y = ydescent + 0.5 * height
        if isinstance(orig_handle, _FilledHeadArrow):
            color = orig_handle.get_edgecolor()
            tip_x = xdescent + 0.82 * width
            head_base_x = xdescent + 0.50 * width
            shaft = Line2D(
                [xdescent, head_base_x],
                [y, y],
                linewidth=orig_handle.get_linewidth(),
                linestyle=orig_handle.get_linestyle(),
                color=color,
                transform=trans,
            )
            head = Polygon(
                [
                    (tip_x, y),
                    (head_base_x, y + 0.34 * height),
                    (head_base_x, y - 0.34 * height),
                ],
                closed=True,
                facecolor=color,
                edgecolor=color,
                linewidth=0,
                transform=trans,
            )
            return [shaft, head]
        arrow = FancyArrowPatch(
            (xdescent, y),
            (xdescent + width, y),
            arrowstyle=orig_handle.get_arrowstyle(),
            mutation_scale=fontsize,
            linewidth=orig_handle.get_linewidth(),
            linestyle=orig_handle.get_linestyle(),
            facecolor=orig_handle.get_edgecolor(),
            edgecolor=orig_handle.get_edgecolor(),
            transform=trans,
        )
        return [arrow]


def draw_optimization_landscape(ax: Axes) -> None:
    """Draw a likelihood landscape with only the mirror update and projection.

    Parameter
    ---------
    ax : matplotlib.axes.Axes
        Panel receiving the gradient ellipse, iterates, arrows, and legend.
        The caller supplies its caption and outer frame.
    """
    ax.set(xlim=(0, 1), ylim=(0, 1))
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
        minimum_x + (left + width - minimum_x) / 6,
    ]
    dot_width = 0.018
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
                linewidth=0.5,
                zorder=3,
            )
        )
    ax.text(
        minimum_x,
        bottom + 0.4 * height,
        "*",
        transform=ax.transAxes,
        fontsize=16,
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
    mirror = _FilledHeadArrow(
        path=MplPath(curve),
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=8,
        color="C6",
        linewidth=0.5,
        zorder=4,
    )
    ax.add_patch(mirror)
    projection = FancyArrowPatch(
        tuple(curve[int(2 / 3 * (len(curve) - 1))]),
        (iterate_xs[1], center_y),
        transform=ax.transAxes,
        arrowstyle="->",
        mutation_scale=8,
        color="black",
        linewidth=0.5,
        connectionstyle="arc3,rad=-0.35",
        shrinkA=0,
        shrinkB=2,
        zorder=4,
    )
    ax.add_patch(projection)
    # Separate legends center each arrow-label pair independently.
    for handle, label, y, color in (
        (mirror, "Mirror update", 0.68, "C6"),
        (projection, "Sinkhorn scaling", 0.60, "black"),
    ):
        legend = Legend(
            ax,
            [handle],
            [label],
            loc="upper center",
            bbox_to_anchor=(0.5, y),
            fontsize=12,
            labelcolor=color,
            frameon=False,
            handlelength=1.6,
            handletextpad=0.4,
            borderaxespad=0,
            handler_map={FancyArrowPatch: _HandlerArrow()},
        )
        ax.add_artist(legend)


def draw_optimization_schematic(
    fig: Figure,
    heptagon_vertices: NDArray[np.float64],
    heptagon_label_y: float,
    ellipse_bounds: Bbox,
    gradient_x: float,
) -> None:
    """Draw mirror and gradient updates with constraint projections.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure receiving the schematic artists.
    heptagon_vertices : NDArray[np.float64]
        Seven feasible-set vertices in figure coordinates.
        Caller draws the feasible-set label above these vertices.
    heptagon_label_y : float
        Figure-coordinate height shared by the feasible-set label,
        likelihood title, and infinite-step-size label.
    ellipse_bounds : matplotlib.transforms.Bbox
        Likelihood-landscape bounds in figure coordinates.
    gradient_x : float
        Horizontal location of the likelihood minimum within the ellipse,
        measured from zero at its left edge to one at its right edge.
    """
    fig_width, fig_height = fig.get_size_inches()
    heptagon_center = heptagon_vertices.mean(axis=0)
    ellipse_x0, ellipse_y0, ellipse_width, ellipse_height = ellipse_bounds.bounds
    ellipse_x1, ellipse_y1 = ellipse_bounds.x1, ellipse_bounds.y1
    fig.patches.append(
        Polygon(
            heptagon_vertices,
            closed=True,
            transform=fig.transFigure,
            facecolor=plt.get_cmap("GnBu")(0.8),
            edgecolor="none",
            alpha=0.25,
            zorder=0.5,
        )
    )

    ellipse_ax = fig.add_axes(
        (ellipse_x0, ellipse_y0, ellipse_width, ellipse_height), zorder=1
    )
    ellipse_ax.patch.set_alpha(0)
    ellipse_ax.axis("off")
    gradient_n = 256
    xx, yy = np.meshgrid(np.linspace(0, 1, gradient_n), np.linspace(0, 1, gradient_n))
    ellipse_width_in = ellipse_width * fig_width
    ellipse_height_in = ellipse_height * fig_height
    gradient_y = 0.5
    asterisk_x = gradient_x
    asterisk_y = 0.4
    vertical_gradient_weight = 3.5
    distance_from_gradient_center = np.sqrt(
        ((xx - gradient_x) * ellipse_width_in) ** 2
        + (vertical_gradient_weight * (yy - gradient_y) * ellipse_height_in) ** 2
    )
    distance_to_right_vertex = np.sqrt(
        ((1 - gradient_x) * ellipse_width_in) ** 2
        + (vertical_gradient_weight * (0.5 - gradient_y) * ellipse_height_in) ** 2
    )
    gradient = np.clip(
        0.8 * distance_from_gradient_center / distance_to_right_vertex, 0, 0.8
    )

    heptagon_anchor = np.array(heptagon_center)
    ellipse_center_fig = np.array(
        [(ellipse_x0 + ellipse_x1) / 2, (ellipse_y0 + ellipse_y1) / 2]
    )
    ellipse_center_in = np.array(
        [ellipse_center_fig[0] * fig_width, ellipse_center_fig[1] * fig_height]
    )
    ellipse_a = ellipse_width_in / 2
    ellipse_b = ellipse_height_in / 2
    heptagon_anchor_in = np.array(
        [heptagon_anchor[0] * fig_width, heptagon_anchor[1] * fig_height]
    )
    point_rel = heptagon_anchor_in - ellipse_center_in
    tangent_a = point_rel[0] / ellipse_a
    tangent_b = point_rel[1] / ellipse_b
    tangent_r = np.hypot(tangent_a, tangent_b)
    tangent_phi = np.arctan2(tangent_b, tangent_a)
    tangent_angles = tangent_phi + np.array([1, -1]) * np.arccos(1 / tangent_r)
    ellipse_tangent_points = np.column_stack(
        [
            (ellipse_center_in[0] + ellipse_a * np.cos(tangent_angles)) / fig_width,
            (ellipse_center_in[1] + ellipse_b * np.sin(tangent_angles)) / fig_height,
        ]
    )
    ellipse_lower_tangent_point = ellipse_tangent_points[
        np.argmin(ellipse_tangent_points[:, 1])
    ]
    ellipse_top_point = np.array([ellipse_center_fig[0], ellipse_y1])
    fig.patches.append(
        Polygon(
            [heptagon_anchor, ellipse_lower_tangent_point, ellipse_top_point],
            closed=True,
            transform=fig.transFigure,
            facecolor="black",
            edgecolor="none",
            alpha=0.25,
            zorder=0.7,
        )
    )

    ellipse_clip = Ellipse(
        (0.5, 0.5), width=1.0, height=1.0, transform=ellipse_ax.transAxes
    )
    ellipse_image = ellipse_ax.imshow(
        gradient,
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap="GnBu",
        interpolation="bilinear",
        aspect="auto",
        vmin=0,
        vmax=1,
    )
    ellipse_image.set_clip_path(ellipse_clip)
    ellipse_ax.text(
        asterisk_x,
        asterisk_y,
        "*",
        color="black",
        fontsize=16,
        ha="center",
        va="center",
        transform=ellipse_ax.transAxes,
    )
    eta_inf_pos = (ellipse_x1, heptagon_label_y)
    eta_inf_arrow_end = (eta_inf_pos[0], eta_inf_pos[1] - 0.012)
    fig.text(
        *eta_inf_pos, r"$\eta\to\infty$", fontsize=8, ha="right", va="center", color="k"
    )
    gradient_center_fig = (
        ellipse_x0 + gradient_x * ellipse_width,
        ellipse_y0 + gradient_y * ellipse_height,
    )
    ellipse_right_vertex = (ellipse_x1, ellipse_y0 + 0.5 * ellipse_height)
    dot_radius = 0.004
    intermediate_dot_positions = []
    for dot_fraction in [1 / 6, 1 / 3]:
        intermediate_dot_pos = (
            gradient_center_fig[0]
            + dot_fraction * (ellipse_right_vertex[0] - gradient_center_fig[0]),
            gradient_center_fig[1]
            + dot_fraction * (ellipse_right_vertex[1] - gradient_center_fig[1]),
        )
        intermediate_dot_positions.append(np.array(intermediate_dot_pos))
        fig.patches.append(
            Circle(
                intermediate_dot_pos,
                radius=dot_radius,
                transform=fig.transFigure,
                facecolor="none",
                edgecolor="black",
                linewidth=0.5,
                zorder=2,
            )
        )
    dot_pos = (
        ellipse_x0 + (ellipse_x1 - gradient_center_fig[0]),
        gradient_center_fig[1],
    )
    fig.patches.append(
        Circle(
            dot_pos,
            radius=dot_radius,
            transform=fig.transFigure,
            facecolor="none",
            edgecolor="black",
            linewidth=0.5,
            zorder=2,
        )
    )
    eta_zero_label = fig.text(
        dot_pos[0] - 0.012,
        dot_pos[1],
        r"$\eta=0$",
        fontsize=8,
        ha="right",
        va="center",
        color="k",
    )
    curve_t = np.linspace(0, 1, 100)
    eta_zero_dot_direction = np.array(eta_inf_arrow_end) - np.array(dot_pos)
    eta_zero_dot_direction /= np.linalg.norm(eta_zero_dot_direction)
    eta_zero_edge_pos = np.array(dot_pos) + dot_radius * eta_zero_dot_direction
    curve_start = eta_zero_edge_pos
    curve_end = curve_start + 0.990 * (np.array(eta_inf_arrow_end) - curve_start)
    curve_direction = curve_end - curve_start
    curve_normal = np.array([-curve_direction[1], curve_direction[0]])
    curve_normal /= np.linalg.norm(curve_normal)
    curve = (
        curve_start
        + curve_t[:, None] * curve_direction
        + 0.012 * np.sin(2 * np.pi * curve_t)[:, None] * curve_normal
    )
    curve[0] = curve_start
    curve[-1] = curve_end
    fig.lines.append(
        Line2D(
            curve[:, 0],
            curve[:, 1],
            color="C6",
            linewidth=0.5,
            transform=fig.transFigure,
            zorder=3.8,
        )
    )
    curve_label_t = 0.55
    curve_label_point = (
        curve_start
        + curve_label_t * curve_direction
        + 0.012 * np.sin(2 * np.pi * curve_label_t) * curve_normal
        + 0.010 * curve_normal
        + np.array([0.0, 0.006])
    )
    fig.text(
        curve_label_point[0],
        curve_label_point[1],
        r"$-\nabla f$",
        fontsize=8,
        ha="right",
        va="center",
        color="k",
    )
    eta_arrow_tip = np.array(eta_inf_arrow_end)
    eta_arrow_direction = eta_arrow_tip - eta_zero_edge_pos
    eta_arrow_base = _add_filled_arrowhead(
        fig, eta_arrow_tip, eta_arrow_direction, color="C6", zorder=4.1
    )
    fig.lines.append(
        Line2D(
            [eta_zero_edge_pos[0], eta_arrow_base[0]],
            [eta_zero_edge_pos[1], eta_arrow_base[1]],
            color="C6",
            linewidth=0.5,
            linestyle=":",
            transform=fig.transFigure,
            zorder=4,
        )
    )
    curved_connector_start = curve[int(2 / 3 * (len(curve) - 1))]
    fig.patches.append(
        FancyArrowPatch(
            curved_connector_start,
            (
                float(intermediate_dot_positions[0][0]),
                float(intermediate_dot_positions[0][1]),
            ),
            transform=fig.transFigure,
            arrowstyle="->",
            mutation_scale=8,
            color="k",
            linewidth=0.5,
            linestyle="-",
            connectionstyle="arc3,rad=-0.35",
            zorder=4.2,
            clip_on=False,
            shrinkA=0,
            shrinkB=2,
        )
    )
    dot_to_eta = np.array(eta_inf_arrow_end) - eta_zero_edge_pos
    dotted_connector_t = (
        intermediate_dot_positions[1][0] - eta_zero_edge_pos[0]
    ) / dot_to_eta[0]
    dotted_connector_start = np.array(
        [
            intermediate_dot_positions[1][0],
            eta_zero_edge_pos[1] + dotted_connector_t * dot_to_eta[1],
        ]
    )
    fig.patches.append(
        FancyArrowPatch(
            (
                float(dotted_connector_start[0]),
                float(dotted_connector_start[1]),
            ),
            (
                float(intermediate_dot_positions[1][0]),
                float(intermediate_dot_positions[1][1]),
            ),
            transform=fig.transFigure,
            arrowstyle="->",
            mutation_scale=8,
            color="k",
            linewidth=0.5,
            linestyle=":",
            zorder=4.2,
            clip_on=False,
            shrinkA=0,
            shrinkB=2,
        )
    )

    fig.draw_without_rendering()
    inv_fig = fig.transFigure.inverted()
    eta_zero_bbox = eta_zero_label.get_window_extent().transformed(inv_fig)
    colorbar_center_x = (eta_zero_bbox.x0 + eta_zero_bbox.x1) / 2 - 0.1
    colorbar_title = fig.text(
        colorbar_center_x,
        heptagon_label_y,
        r"$\leftarrow$ Lower negative loglikelihood $f$",
        fontsize=8,
        ha="center",
        va="center",
    )
    fig.draw_without_rendering()
    title_bbox = colorbar_title.get_window_extent().transformed(inv_fig)
    colorbar_width = max(title_bbox.x1 - title_bbox.x0 + 0.012, 0.19)
    colorbar_x0 = colorbar_center_x - colorbar_width / 2
    colorbar_x1 = colorbar_center_x + colorbar_width / 2
    colorbar_y0 = heptagon_label_y - 0.023
    colorbar_height = 0.009
    colorbar_ax = fig.add_axes(
        (colorbar_x0, colorbar_y0, colorbar_x1 - colorbar_x0, colorbar_height), zorder=2
    )
    colorbar_ax.imshow(
        np.linspace(0, 0.8, 256)[None, :], cmap="GnBu", aspect="auto", vmin=0, vmax=1
    )
    colorbar_ax.axis("off")
    legend_handles = [
        _FilledHeadArrow(
            (0, 0),
            (1, 0),
            arrowstyle="-|>",
            facecolor="C6",
            edgecolor="C6",
            linewidth=0.5,
            linestyle="-",
        ),
        _FilledHeadArrow(
            (0, 0),
            (1, 0),
            arrowstyle="-|>",
            facecolor="C6",
            edgecolor="C6",
            linewidth=0.5,
            linestyle=":",
        ),
        FancyArrowPatch(
            (0, 0), (1, 0), arrowstyle="->", color="k", linewidth=0.5, linestyle="-"
        ),
        FancyArrowPatch(
            (0, 0), (1, 0), arrowstyle="->", color="k", linewidth=0.5, linestyle=":"
        ),
    ]
    legend_labels = [
        r"$D_{\mathrm{KL}}$ mirror update",
        r"$L^2$ gradient update",
        r"$D_{\mathrm{KL}}$ projection",
        r"$L^2$ projection",
    ]
    schematic_legend = fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(colorbar_center_x, colorbar_y0 - 0.006),
        ncol=2,
        fontsize=8,
        frameon=False,
        handlelength=1.6,
        handletextpad=0.4,
        columnspacing=1.0,
        labelspacing=0.3,
        borderaxespad=0,
        handler_map={FancyArrowPatch: _HandlerArrow()},
    )
    for text in schematic_legend.get_texts()[:2]:
        text.set_color("C6")

    for i in range(len(heptagon_vertices)):
        for j in range(i + 1, len(heptagon_vertices)):
            fig.lines.append(
                Line2D(
                    [heptagon_vertices[i, 0], heptagon_vertices[j, 0]],
                    [heptagon_vertices[i, 1], heptagon_vertices[j, 1]],
                    color="black",
                    linewidth=0.5,
                    transform=fig.transFigure,
                    zorder=0.4,
                )
            )
