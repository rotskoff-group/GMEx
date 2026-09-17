"""scripts/toys_common.py

Analysis and panel drawing shared by toy-model figures.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from numpy.typing import NDArray
from utils import artist_bbox_in_figure, bbox_center, legend_unique, matching_paths

from gmex.nakajima_zwanzig import get_Ks_from_Us
from gmex.utils import load_times_macrostates


class ToySummary(TypedDict):
    """Trajectory excerpt, reference operators, and replicate error summaries.

    Attributes
    ----------
    trace : list[int]
        First 101 observed macrostates of the first trajectory.
    nmacro : int
        Number of observed macrostates.
    Us_true : torch.Tensor
        Analytic finite-time propagators including lag zero.
    Ks_diagrammatic : torch.Tensor
        Memory kernels recursively from analytic propagators.
    Ks_analytic : torch.Tensor
        Analytic memory kernels.
    Gs_true : torch.Tensor
        Analytic time-local propagators, including lag zero.
    plot_lags : numpy.ndarray
        Integer lag coordinates for propagators.
    err_U_means, err_G_means, err_K_means : numpy.ndarray
        Mean spectral-norm estimation errors indexed by lag and sample size.
    err_U_stderrs, err_G_stderrs, err_K_stderrs : numpy.ndarray
        Standard errors across replicates indexed by lag and sample size.
    """

    trace: list[int]
    nmacro: int
    Us_true: torch.Tensor
    Ks_diagrammatic: torch.Tensor
    Ks_analytic: torch.Tensor
    Gs_true: torch.Tensor
    plot_lags: NDArray[np.int64]
    err_U_means: NDArray[np.float64]
    err_U_stderrs: NDArray[np.float64]
    err_G_means: NDArray[np.float64]
    err_G_stderrs: NDArray[np.float64]
    err_K_means: NDArray[np.float64]
    err_K_stderrs: NDArray[np.float64]


@dataclass
class CycleDrawing:
    """Cycle artists and dimensions needed for subsequent figure alignment.

    Parameters
    ----------
    top_rate_label, left_rate_label, bottom_rate_label : matplotlib.text.Text
        Outer rate labels measured by figure layout code.
    side_length : float
        Distance between neighboring state centers in data coordinates.
    outer_offset : float
        Offset of outer harpoon from line between state centers.
    outer_trim : float
        Distance trimmed from each end of outer harpoon.
    """

    top_rate_label: Text
    left_rate_label: Text
    bottom_rate_label: Text
    side_length: float
    outer_offset: float
    outer_trim: float


def _n_power10_tag(n: int) -> str:
    """Convert a power-of-ten sample size to its result-directory tag.

    Parameter
    ---------
    n : int
        Sample size, such as `100`.

    Returns
    -------
    tag : str
        Directory tag, such as `"N1e2"`.

    Raises
    ------
    ValueError
        If sample size is not an integer power of ten.
    """
    power = int(np.log10(n))
    if 10**power != n:
        raise ValueError(f"Expected integer power of ten, got {n}.")
    return f"N1e{power}"


def _replicate_operator_errors(
    replicate_dir: Path,
    Us_true: torch.Tensor,
    Ks_analytic: torch.Tensor,
    Gs_true: torch.Tensor,
    n_lags_trunc: int,
    n_reps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calculate spectral-norm errors for all fits at one sample size.

    Parameters
    ----------
    replicate_dir : pathlib.Path
        Directory containing replicate propagator estimates.
    Us_true, Ks_analytic, Gs_true : torch.Tensor
        Reference finite-time propagators, kernels, and time-local propagators.
    n_lags_trunc : int
        Number of lags to compare, starting at one for propagators and zero for kernels.
    n_reps : int
        Expected number of replicate fits for each propagator family.

    Returns
    -------
    U_errors, K_errors, G_errors : torch.Tensor
        Errors indexed by replicate and lag.
    """
    U_paths = matching_paths(replicate_dir, "toy-Us-rep*.pt")
    G_paths = matching_paths(replicate_dir, "toy-Gs-rep*.pt")
    assert len(U_paths) == len(G_paths) == n_reps

    U_errors = torch.empty(
        (len(U_paths), n_lags_trunc), dtype=torch.float64, device="cpu"
    )
    K_errors = torch.empty(
        (len(U_paths), n_lags_trunc), dtype=torch.float64, device="cpu"
    )
    G_errors = torch.empty(
        (len(G_paths), n_lags_trunc), dtype=torch.float64, device="cpu"
    )

    for j, path in enumerate(U_paths):
        Us_est = torch.load(path, weights_only=True).to("cpu")
        Us_diff = Us_true[1 : n_lags_trunc + 1] - Us_est[1 : n_lags_trunc + 1]
        U_errors[j] = torch.linalg.matrix_norm(Us_diff, ord=2)

        Ks_est = get_Ks_from_Us(Us_est, verbose=False)
        Ks_diff = Ks_analytic[:n_lags_trunc] - Ks_est[:n_lags_trunc]
        K_errors[j] = torch.linalg.matrix_norm(Ks_diff, ord=2)

    for j, path in enumerate(G_paths):
        Gs_est = torch.load(path, weights_only=True).to("cpu")
        Gs_diff = Gs_true[1 : n_lags_trunc + 1] - Gs_est[1 : n_lags_trunc + 1]
        G_errors[j] = torch.linalg.matrix_norm(Gs_diff, ord=2)

    return U_errors, K_errors, G_errors


def load_toy_summary(
    data_dir: Path,
    result_dir: Path,
    n_steps: list[int],
    n_lags_trunc: int,
    n_reps: int,
) -> ToySummary:
    """Load one toy dataset, reference operators, and replicate error summaries.

    Parameters
    ----------
    data_dir : pathlib.Path
        Toy-specific directory containing trajectories and analytic operators.
    result_dir : pathlib.Path
        Toy-specific directory containing subdirectory for each sample size.
    n_steps : list[int]
        Trajectory lengths used for fitting, each an integer power of ten.
    n_lags_trunc : int
        Number of fitted lags included in error summaries.
    n_reps : int
        Expected number of replicate fits at each sample size.

    Returns
    -------
    summary : ToySummary
        Data needed by trajectory, operator, and estimation-error panels.
    """
    _, _, _, data, nmacro = load_times_macrostates(data_dir, "cpu")
    assert data is not None
    trace = data[0][:101]
    del data  # Release the full trajectories after taking the excerpt.

    Us_true = torch.load(data_dir / "toy-Us-true.pt", weights_only=True).to("cpu")
    Ks_diagrammatic = get_Ks_from_Us(Us_true, verbose=False).to("cpu")
    Ks_analytic = torch.load(data_dir / "toy-Ks-true.pt", weights_only=True).to("cpu")
    Gs_true = torch.load(data_dir / "toy-Gs-true.pt", weights_only=True).to("cpu")
    plot_lags = np.arange(Us_true.shape[0])

    err_U_means = np.empty((n_lags_trunc, len(n_steps)))
    err_U_stderrs = np.empty((n_lags_trunc, len(n_steps)))
    err_G_means = np.empty((n_lags_trunc, len(n_steps)))
    err_G_stderrs = np.empty((n_lags_trunc, len(n_steps)))
    err_K_means = np.empty((n_lags_trunc, len(n_steps)))
    err_K_stderrs = np.empty((n_lags_trunc, len(n_steps)))

    for i, n in enumerate(n_steps):
        U_errors, K_errors, G_errors = _replicate_operator_errors(
            result_dir / _n_power10_tag(n),
            Us_true,
            Ks_analytic,
            Gs_true,
            n_lags_trunc,
            n_reps,
        )
        err_U_means[:, i] = U_errors.mean(dim=0)
        err_U_stderrs[:, i] = U_errors.std(dim=0) / np.sqrt(U_errors.shape[0])
        err_G_means[:, i] = G_errors.mean(dim=0)
        err_G_stderrs[:, i] = G_errors.std(dim=0) / np.sqrt(G_errors.shape[0])
        err_K_means[:, i] = K_errors.mean(dim=0)
        err_K_stderrs[:, i] = K_errors.std(dim=0) / np.sqrt(K_errors.shape[0])

    return {
        "trace": trace,
        "nmacro": nmacro,
        "Us_true": Us_true,
        "Ks_diagrammatic": Ks_diagrammatic,
        "Ks_analytic": Ks_analytic,
        "Gs_true": Gs_true,
        "plot_lags": plot_lags,
        "err_U_means": err_U_means,
        "err_U_stderrs": err_U_stderrs,
        "err_G_means": err_G_means,
        "err_G_stderrs": err_G_stderrs,
        "err_K_means": err_K_means,
        "err_K_stderrs": err_K_stderrs,
    }


def _draw_harpoon(
    ax: Axes,
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    barb_side: NDArray[np.float64],
) -> None:
    """Draw straight transition arrow with a single barb.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes on which to draw arrow in data coordinates.
    start, end : numpy.ndarray
        Two-dimensional arrow endpoints.
    barb_side : numpy.ndarray
        Direction from shaft toward barb.
    """
    start = np.array(start, dtype=float)
    end = np.array(end, dtype=float)
    barb_side = np.array(barb_side, dtype=float)

    direction = end - start
    direction /= np.linalg.norm(direction)
    barb_side /= np.linalg.norm(barb_side)

    barb_end = end - direction * 0.08 + barb_side * 0.05
    ax.plot([start[0], end[0]], [start[1], end[1]], color="black", lw=0.5)
    ax.plot([end[0], barb_end[0]], [end[1], barb_end[1]], color="black", lw=0.5)


def draw_cycle(
    ax: Axes,
    outer_labels: tuple[str, str, str, str],
    inner_labels: tuple[str, str, str, str],
) -> CycleDrawing:
    """Draw four-state cycle with coarse-graining box and rate labels.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes allocated to cycle panel.
    outer_labels : tuple[str, str, str, str]
        Labels on top, left, bottom, and right outer transitions.
    inner_labels : tuple[str, str, str, str]
        Labels on right, bottom, left, and top inner transitions.

    Returns
    -------
    drawing : CycleDrawing
        Label artists and dimensions used by later panel positioning.
    """
    side_length = 1.80
    circle_radius = 0.30
    state_positions = {
        "M1": np.array([side_length, side_length]),
        "M2": np.array([0.0, side_length]),
        "M3": np.array([0.0, 0.0]),
        "M4": np.array([side_length, 0.0]),
    }
    state_labels = {
        "M1": r"$\mu_3$",
        "M2": r"$\mu_4$",
        "M3": r"$\mu_1$",
        "M4": r"$\mu_2$",
    }

    outer_offset = 0.10
    outer_trim = float(np.sqrt(circle_radius**2 - outer_offset**2))
    outer_label_offset = circle_radius - outer_offset
    right_outer_label_offset = outer_label_offset + 0.05
    left_outer_label_offset = outer_label_offset + 0.1
    outer_harpoons = [
        ("M1", "M2", (0.0, 1.0), outer_label_offset),
        ("M2", "M3", (-1.0, 0.0), left_outer_label_offset),
        ("M3", "M4", (0.0, -1.0), outer_label_offset),
        ("M4", "M1", (1.0, 0.0), right_outer_label_offset),
    ]
    outer_rate_labels = []
    for (state_i, state_j, outside, label_offset), label in zip(
        outer_harpoons, outer_labels, strict=True
    ):
        start = state_positions[state_i]
        end = state_positions[state_j]
        outside_direction = np.array(outside)
        direction = end - start
        direction /= np.linalg.norm(direction)
        harpoon_start = (
            start + outer_offset * outside_direction + outer_trim * direction
        )
        harpoon_end = end + outer_offset * outside_direction - outer_trim * direction
        _draw_harpoon(ax, harpoon_start, harpoon_end, outside_direction)
        rate_label_position = (
            harpoon_start + harpoon_end
        ) / 2 + label_offset * outside_direction
        outer_rate_labels.append(
            ax.text(
                float(rate_label_position[0]),
                float(rate_label_position[1]),
                label,
                fontsize=8,
                ha="center",
                va="center",
            )
        )

    inner_offset = 0.09
    inner_trim = np.sqrt(circle_radius**2 - inner_offset**2)
    inner_label_offset = circle_radius - inner_offset + 0.05
    inner_label_offset_close = inner_label_offset - 0.03
    inner_label_offset_far = inner_label_offset + 0.03
    inner_harpoons = [
        ("M1", "M4", (-1.0, 0.0), inner_label_offset_far),
        ("M4", "M3", (0.0, 1.0), inner_label_offset_close),
        ("M3", "M2", (1.0, 0.0), inner_label_offset_far),
        ("M2", "M1", (0.0, -1.0), inner_label_offset_close),
    ]
    for (state_i, state_j, inside, label_offset), label in zip(
        inner_harpoons, inner_labels, strict=True
    ):
        start = state_positions[state_i]
        end = state_positions[state_j]
        inside_direction = np.array(inside)
        direction = end - start
        direction /= np.linalg.norm(direction)
        harpoon_start = start + inner_offset * inside_direction + inner_trim * direction
        harpoon_end = end + inner_offset * inside_direction - inner_trim * direction
        _draw_harpoon(ax, harpoon_start, harpoon_end, inside_direction)
        rate_label_position = (
            harpoon_start + harpoon_end
        ) / 2 + label_offset * inside_direction
        ax.text(
            float(rate_label_position[0]),
            float(rate_label_position[1]),
            label,
            fontsize=8,
            ha="center",
            va="center",
        )

    box_x_pad = 0.06
    box_y_pad = 0.22
    ax.add_patch(
        Rectangle(
            (-circle_radius - box_x_pad, side_length - circle_radius - box_y_pad),
            side_length + 2 * (circle_radius + box_x_pad),
            2 * (circle_radius + box_y_pad),
            fill=False,
            edgecolor="black",
            linewidth=0.5,
            linestyle=":",
            zorder=1,
        )
    )

    for state, position in state_positions.items():
        ax.add_patch(
            Circle(
                (float(position[0]), float(position[1])),
                radius=circle_radius,
                facecolor="white",
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
        )
        ax.text(
            float(position[0]),
            float(position[1]),
            state_labels[state],
            fontsize=8,
            ha="center",
            va="center",
            zorder=4,
        )

    x_plot_margin = circle_radius + box_x_pad + 0.02
    y_plot_margin = circle_radius + box_y_pad + 0.02
    ax.set_xlim(-x_plot_margin, side_length + x_plot_margin)
    ax.set_ylim(-y_plot_margin, side_length + y_plot_margin)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("W")
    ax.axis("off")

    return CycleDrawing(
        top_rate_label=outer_rate_labels[0],
        left_rate_label=outer_rate_labels[1],
        bottom_rate_label=outer_rate_labels[2],
        side_length=side_length,
        outer_offset=outer_offset,
        outer_trim=outer_trim,
    )


def fit_cycle_bounds(
    fig: Figure, cycle_ax: Axes, trace_ax: Axes, cycle: CycleDrawing
) -> Bbox:
    """Size cycle bounds to span trace labels without moving either panel.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure drawn before measuring its labels.
    cycle_ax : matplotlib.axes.Axes
        Cycle panel in its original position.
    trace_ax : matplotlib.axes.Axes
        Trace panel whose top state label and time label set the vertical span.
    cycle : CycleDrawing
        Rate labels used to measure the cycle's vertical span.

    Returns
    -------
    matplotlib.transforms.Bbox
        Bounds in figure coordinates, retaining the cycle's aspect ratio and
        left edge. Original bounds are returned if either label span is empty.
    """
    top_rate_y = bbox_center(artist_bbox_in_figure(fig, cycle.top_rate_label))[1]
    bottom_rate_y = bbox_center(artist_bbox_in_figure(fig, cycle.bottom_rate_label))[1]
    top_state_y = top_ytick_y(fig, trace_ax)
    time_label_y = bbox_center(artist_bbox_in_figure(fig, trace_ax.xaxis.label))[1]
    bounds = cycle_ax.get_position()
    rate_span = top_rate_y - bottom_rate_y
    target_span = top_state_y - time_label_y
    if rate_span <= 0 or target_span <= 0:
        return bounds

    top_rate_fraction = (top_rate_y - bounds.y0) / bounds.height
    bottom_rate_fraction = (bottom_rate_y - bounds.y0) / bounds.height
    height = target_span / (top_rate_fraction - bottom_rate_fraction)
    scale = height / bounds.height
    width = bounds.width * scale
    bottom = time_label_y - bottom_rate_fraction * height
    return Bbox.from_bounds(bounds.x0, bottom, width, height)


def aligned_cycle_bounds(
    fig: Figure,
    cycle_ax: Axes,
    cycle: CycleDrawing,
    scaled_bounds: Bbox,
    target_ax: Axes,
) -> Bbox:
    """Align a scaled cycle's left rate label with an operator tick label.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure drawn before measuring its labels.
    cycle_ax : matplotlib.axes.Axes
        Cycle panel in its original position.
    cycle : CycleDrawing
        Left rate label to align.
    scaled_bounds : matplotlib.transforms.Bbox
        Proposed cycle bounds in figure coordinates.
    target_ax : matplotlib.axes.Axes
        Operator panel whose highest visible tick label sets the left edge.

    Returns
    -------
    matplotlib.transforms.Bbox
        Cycle bounds translated horizontally to align the labels.

    Notes
    -----
    Scaling an axes moves label centers but leaves text sizes unchanged. This
    permits measuring the proposed label position before moving the axes.
    """
    target_labels = [
        artist_bbox_in_figure(fig, label)
        for label in target_ax.get_yticklabels()
        if label.get_visible()
    ]
    if not target_labels:
        return scaled_bounds

    target_bounds = max(target_labels, key=lambda bounds: bbox_center(bounds)[1])
    original_bounds = cycle_ax.get_position()
    label_bounds = artist_bbox_in_figure(fig, cycle.left_rate_label)
    label_center = bbox_center(label_bounds)[0]
    label_fraction = (label_center - original_bounds.x0) / original_bounds.width
    scaled_label_left = (
        scaled_bounds.x0 + label_fraction * scaled_bounds.width - label_bounds.width / 2
    )
    left = scaled_bounds.x0 + target_bounds.x0 - scaled_label_left
    return Bbox.from_bounds(
        left, scaled_bounds.y0, scaled_bounds.width, scaled_bounds.height
    )


def trace_reference_bounds(
    cycle_bounds: Bbox,
    trace_bounds: Bbox,
    trace_tick_right: float,
    right_edge: float,
    wspace: float,
) -> Bbox:
    """Fit trace tick labels to the right edge and calculate the cycle gap.

    Parameters
    ----------
    cycle_bounds : matplotlib.transforms.Bbox
        Cycle bounds in figure coordinates.
    trace_bounds : matplotlib.transforms.Bbox
        Trace bounds before this spacing calculation.
    trace_tick_right : float
        Rightmost trace tick-label edge in figure coordinates.
    right_edge : float
        Target right edge for the trace tick labels in figure coordinates.
    wspace : float
        Gap as a fraction of the mean cycle and available trace widths.

    Returns
    -------
    matplotlib.transforms.Bbox
        Trace bounds after reserving room for its tick labels and cycle gap.

    Notes
    -----
    The gap uses the trace width before its left edge moves. Retaining these
    intermediate bounds lets later layout calculations preserve that spacing
    convention without repositioning or redrawing the trace.
    """
    available_width = trace_bounds.width - (trace_tick_right - right_edge)
    available_bounds = Bbox.from_bounds(
        trace_bounds.x0, trace_bounds.y0, available_width, trace_bounds.height
    )
    gap = wspace * (cycle_bounds.width + available_bounds.width) / 2
    left = cycle_bounds.x1 + gap
    return Bbox.from_bounds(
        left, available_bounds.y0, available_bounds.x1 - left, available_bounds.height
    )


def plot_operator_panels(
    axes: tuple[Axes, Axes, Axes], summary: ToySummary, g_cutoff: int
) -> None:
    """Plot finite-time propagators, memory kernels, and time-local propagators.

    Parameters
    ----------
    axes : tuple[matplotlib.axes.Axes, matplotlib.axes.Axes, matplotlib.axes.Axes]
        Axes for finite-time propagators, kernels, and time-local propagators.
    summary : ToySummary
        Analytic operators and lag coordinates for toy model.
    g_cutoff : int
        Lag at which to draw time-local propagator cutoff line.
    """
    ax_U, ax_K, ax_G = axes
    plot_lags = summary["plot_lags"]
    Us_true = summary["Us_true"]
    Ks_diagrammatic = summary["Ks_diagrammatic"]
    Ks_analytic = summary["Ks_analytic"]
    Gs_true = summary["Gs_true"]

    ax_U.plot(
        plot_lags, Us_true.reshape(Us_true.shape[0], -1).cpu(), c="C1", linewidth=0.5
    )
    ax_U.set_xticks(plot_lags)
    ax_U.set_xlim(plot_lags[0], plot_lags[-1])
    ax_U.set_ylim(0.0, 1.0)
    ax_U.set_xlabel(r"Lagtime $n\tau$", fontsize=8)
    ax_U.set_ylabel(r"$U_{ij}^{(n)}$", fontsize=8)

    ax_K.plot(
        plot_lags[:-1],
        Ks_diagrammatic.reshape(Ks_diagrammatic.shape[0], -1).cpu(),
        c="C0",
        linestyle=":",
        linewidth=0.5,
        label="Diagrammatic",
    )
    ax_K.plot(
        plot_lags[:-1],
        Ks_analytic.reshape(Ks_analytic.shape[0], -1).cpu(),
        c="C0",
        alpha=0.5,
        linewidth=0.5,
        label="Analytic",
    )
    ax_K.set_yscale("log")
    legend_unique(ax_K, fontsize=6, handlelength=1.0)
    ax_K.set_xticks(plot_lags[:-1])
    ax_K.set_yticks([1e-1, 1e-5, 1e-9])
    ax_K.set_xlim(plot_lags[0], plot_lags[-2])
    ax_K.set_xlabel(r"Delay $n\tau$", fontsize=8)
    ax_K.set_ylabel(r"$K_{ij}^{(n)}$", fontsize=8)

    ax_G.plot(
        plot_lags, Gs_true.reshape(Gs_true.shape[0], -1).cpu(), c="C0", linewidth=0.5
    )
    ax_G.axvline(x=g_cutoff, color="k", linestyle="--", linewidth=0.5, label="Cutoff")
    ax_G.legend(fontsize=6, handlelength=1.0)
    ax_G.set_xticks(plot_lags)
    ax_G.set_xlim(plot_lags[0], plot_lags[-1])
    ax_G.set_xlabel(r"Lagtime $n\tau$", fontsize=8)
    ax_G.set_ylabel(r"$G_{ij}^{(n)}$", fontsize=8)


def plot_error_curves(
    ax: Axes,
    n_steps: list[int],
    means: NDArray[np.float64],
    stderrs: NDArray[np.float64],
    ci_multiplier: float,
    color: str,
    labels: tuple[str, str, str],
) -> list[ErrorbarContainer]:
    """Draw three lag-specific estimation-error curves and confidence bars.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes allocated to estimation-error panel.
    n_steps : list[int]
        Sample sizes at which operators are estimated.
    means, stderrs : numpy.ndarray
        Mean errors and standard errors indexed by lag and sample size.
    ci_multiplier : float
        Student-distribution quantile multiplying each standard error.
    color : str
        Matplotlib color shared by all three curves.
    labels : tuple[str, str, str]
        Legend labels for solid, dashed, and dotted curves.

    Returns
    -------
    curves : list[matplotlib.container.ErrorbarContainer]
        Error-bar artists in increasing lag order.
    """
    curves = []
    for lag, (linestyle, label) in enumerate(
        zip(("-", "--", ":"), labels, strict=True)
    ):
        curves.append(
            ax.errorbar(
                n_steps,
                means[lag],
                ci_multiplier * stderrs[lag],
                color=color,
                linewidth=0.5,
                linestyle=linestyle,
                capsize=1,
                label=label,
            )
        )
    return curves


def ylabel_x(fig: Figure, ax: Axes) -> float:
    """Measure horizontal center of a y-axis label in figure coordinates.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure with current coordinate system to use without redrawing.
    ax : matplotlib.axes.Axes
        Axes containing y-axis label.

    Returns
    -------
    x : float
        Horizontal label center in figure coordinates.
    """
    return bbox_center(artist_bbox_in_figure(fig, ax.yaxis.label))[0]


def top_ytick_y(fig: Figure, ax: Axes) -> float:
    """Measure vertical center of highest visible y-axis tick label.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure with current coordinate system to use without redrawing.
    ax : matplotlib.axes.Axes
        Axes with at least one visible y-axis tick label.

    Returns
    -------
    y : float
        Vertical label center in figure coordinates.
    """
    tick_bboxes = [
        artist_bbox_in_figure(fig, ticklabel)
        for ticklabel in ax.get_yticklabels()
        if ticklabel.get_visible()
    ]
    top_bbox = max(tick_bboxes, key=lambda bbox: bbox_center(bbox)[1])
    return bbox_center(top_bbox)[1]
