"""scripts/postprocess/toys_benchmark.py

Benchmark mirror-descent-based GME parameterizations against ground truth.
Compares naive baselines from normalization and inversion.
This script takes about 30 s to run.
"""

### IMPORTS ###
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MultipleLocator, NullFormatter
from numpy.typing import NDArray
from scipy.stats import t as student
from utils import apply_plot_style, artist_bbox_in_figure, style_axes

from gmex.markov_process import MarkovChain
from gmex.nakajima_zwanzig import get_Ks_from_Us
from gmex.utils import (
    get_data_dir,
    get_results_dir,
    load_times_macrostates,
    n_power10_tag,
    reshape_trajs,
    tv_distance,
)

### CONFIGURATIONS ###
N_STEPS_U = (256, 1024)  # total observation times for U and K estimates
N_STEPS_G = (int(1e2), int(1e3))  # total observation times for G estimates
N_STEPS_LIM_DIST = tuple(
    i**2 for i in range(8, 33, 4)
)  # total observation times for stationary distribution
N_ITERS_ORIGINAL = 10  # for comparing G parameterizations
N_ITERS_REVISION = 64  # for comparing U parameterizations
N_LAGS_TRUNC_ORIGINAL = 3  # maximum lag for G estimates
N_LAGS_TRUNC_REVISION = 10  # maximum lag for U estimates
CI_PCT = 0.95  # confidence level for iteration-averaged errors
DEVICE = "cpu"  # this doesn't slow things down much

DATA_DIR_ORIGINAL = get_data_dir() / "toys_original"  # for ground-truth propagators
DATA_DIR_REVISION = (
    get_data_dir() / "toys_revision"
)  # for limiting distribution convergence
TRUE_US_FN = "toy-Us-true.pt"
TRUE_KS_FN = "toy-Ks-true.pt"  # computed analytically
TRUE_GS_FN = "toy-Gs-true.pt"

RES_DIR_ORIGINAL = get_results_dir() / "toys_original"
RES_DIR_REVISION = get_results_dir() / "toys_revision"
TOY_NAMES = ["schematic", "adversarial"]
SETUP_NAMES = ["long", "short"]
REP_US_FN = "toy-Us-rep{rep}.pt"
REP_US_NAIVE_FN = "toy-Us-naive-rep{rep}.pt"
REP_GS_FN = "toy-Gs-rep{rep}.pt"
REP_GS_NAIVE_FN = "toy-Gs-naive-rep{rep}.pt"
FIG_FNS = {
    "schematic": "benchmark-schematic.pdf",
    "adversarial": "benchmark-adversarial.pdf",
}


### HELPERS ###
def _get_true_lim_dist(toy_name: str) -> NDArray[np.float64]:
    """Get limiting probability vector from ground-truth propagators.

    Parameter
    ---------
    toy_name : str
        Toy-model rates name (`'schematic'` or `'adversarial'`).

    Returns
    -------
    NDArray[np.float64]
        Ground-truth limiting probability vector.
    """
    Us_true = torch.load(
        DATA_DIR_ORIGINAL / toy_name / TRUE_US_FN,
        map_location=DEVICE,
        weights_only=True,
    ).to(dtype=torch.float64)
    mc = MarkovChain(Us_true[-1], 1.0, device=DEVICE)
    return mc.stationary_distribution().numpy()


def _load_revision_data(toy_name: str) -> dict[str, list[list[int]]]:
    """Get long- and short-setup revision data.

    Parameter
    ---------
    toy_name : str
        Toy-model rates name (`'schematic'` or `'adversarial'`).

    Returns
    -------
    dict[str, list[list[int]]]
        Long- and short-setup revision data keyed by setup.
    """
    datadir = DATA_DIR_REVISION / str(toy_name)
    setup_trajs: dict[str, list[list[int]]] = {}
    for setup_name in SETUP_NAMES:
        _, _, _, trajs, _ = load_times_macrostates(datadir / setup_name, device=DEVICE)
        assert trajs is not None
        setup_trajs[setup_name] = trajs
    return setup_trajs


def _load_Us_iteration(
    toy_name: str, setup_name: str, n_steps: int, index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load mirror-descent and naive U estimates from one iteration.

    Parameters
    ----------
    toy_name : str
        Toy-model rates name (`'schematic'` or `'adversarial'`).
    setup_name : str
        Record layout (`'long'` or `'short'`).
    n_steps : int
        Total observation time in steps.
    index : int
        Index of iteration to load.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Mirror-descent and naive U estimates.
    """
    if setup_name not in SETUP_NAMES:
        raise ValueError(f"Unrecognized `setup_name`: {setup_name}.")
    if n_steps not in N_STEPS_U:
        raise ValueError(f"Invalid `n_steps`: {n_steps}.")
    if not 0 <= index < N_ITERS_REVISION:
        raise ValueError(
            f"Iteration index {index} out of range [0, {N_ITERS_REVISION})."
        )

    dirname = RES_DIR_REVISION / toy_name / setup_name / f"N{n_steps}"
    mirror_Us = torch.load(dirname / REP_US_FN.format(rep=index), weights_only=True)
    naive_Us = torch.load(
        dirname / REP_US_NAIVE_FN.format(rep=index), weights_only=True
    )
    return mirror_Us, naive_Us


def _load_Gs_iteration(
    toy_name: str, n_steps: int, index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load mirror-descent and naive G estimates from one iteration.

    Parameters
    ----------
    toy_name : str
        Toy-model rates name (`'schematic'` or `'adversarial'`).
    n_steps : int
        Total observation time in steps.
    index : int
        Index of iteration to load.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Mirror-descent and naive G estimates.
    """
    if toy_name not in TOY_NAMES:
        raise ValueError(f"Unrecognized `toy_name`: {toy_name}.")
    if n_steps not in N_STEPS_G:
        raise ValueError(f"Invalid `n_steps`: {n_steps}.")
    if not 0 <= index < N_ITERS_ORIGINAL:
        raise ValueError(
            f"Iteration index {index} out of range [0, {N_ITERS_ORIGINAL})."
        )

    dirname = RES_DIR_ORIGINAL / toy_name / n_power10_tag(n_steps)
    mirror_Gs = torch.load(dirname / REP_GS_FN.format(rep=index), weights_only=True)
    naive_Gs = torch.load(
        dirname / REP_GS_NAIVE_FN.format(rep=index), weights_only=True
    )
    return mirror_Gs, naive_Gs


def _get_lim_dist_errors(toy_name: str) -> NDArray[np.float64]:
    """Get total-variation-errors of stationary-distribution estimates.

    Parameter
    ---------
    toy_name : str
        Toy-model rates name (`'schematic'` or `'adversarial'`).

    Returns
    -------
    NDArray[np.float64]
        Total-variation-errors of stationary-distribution estimates.
        Zeroth dimension indexes iterations 0-63,
        first dimension indexes `'long'` (0) and `'short'` (1) observation layouts,
        and second dimension indexes observation budgets (elements of `N_STEPS_LIM_DIST`).
    """
    if toy_name not in TOY_NAMES:
        raise ValueError(f"Unrecognized `toy_name`: {toy_name}.")

    lim_dist_true = torch.from_numpy(_get_true_lim_dist(toy_name))
    setup_trajs = _load_revision_data(toy_name)
    errors: NDArray[np.float64] = np.empty(
        (N_ITERS_REVISION, len(SETUP_NAMES), len(N_STEPS_LIM_DIST)), dtype=np.float64
    )
    for setup_index, setup_name in enumerate(SETUP_NAMES):
        for sample_index, n_steps in enumerate(N_STEPS_LIM_DIST):
            data = reshape_trajs(
                setup_name, setup_trajs[setup_name], n_steps, N_ITERS_REVISION
            )
            for iteration, records in enumerate(data):
                counts = np.bincount(
                    np.concatenate(records), minlength=len(lim_dist_true)
                )
                lim_dist = counts / counts.sum()
                errors[iteration, setup_index, sample_index] = float(
                    tv_distance(lim_dist_true, torch.from_numpy(lim_dist))
                )
    return errors


def _get_NZUK_errors(toy_name: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Get U and K error-spectral-norm buffers.

    Parameter
    ---------
    toy_name : str
        Toy-model rates name (`'schematic'` or `'adversarial'`).

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        U and K error-spectral-norm buffers.
        Zeroth dimension indexes iterations 0-63;
        first dimension indexes observation layouts long-256,
        short-256, long-1024, and short-1024;
        second dimension indexes mirror descent (0) and naive normalization (1);
        and third dimension indexes lags 1-10 (U) and 0-9 (K).
    """
    if toy_name not in TOY_NAMES:
        raise ValueError(f"Unrecognized `toy_name`: {toy_name}.")

    datadir = DATA_DIR_ORIGINAL / toy_name
    Us_true = torch.load(
        datadir / TRUE_US_FN, map_location=DEVICE, weights_only=True
    ).to(dtype=torch.float64)
    Ks_true = torch.load(
        datadir / TRUE_KS_FN, map_location=DEVICE, weights_only=True
    ).to(dtype=torch.float64)
    if Us_true.ndim != 3 or Us_true.shape[1] != Us_true.shape[2] or len(Us_true) < 2:
        raise ValueError(
            "Ground-truth Us must be stack of square matrices with positive lags."
        )
    n_lags = len(Us_true) - 1
    if Ks_true.shape != (n_lags, *Us_true.shape[1:]):
        raise ValueError(
            "Ground-truth Ks must have one fewer lag than Us and matching state dimensions."
        )

    shape = (N_ITERS_REVISION, len(N_STEPS_U) * len(SETUP_NAMES), 2, n_lags)
    errors_U: NDArray[np.float64] = np.empty(shape, dtype=np.float64)
    errors_K: NDArray[np.float64] = np.empty(shape, dtype=np.float64)
    for sample_index, n_steps in enumerate(N_STEPS_U):
        for setup_index, setup_name in enumerate(SETUP_NAMES):
            layout_index = sample_index * len(SETUP_NAMES) + setup_index
            for iteration in range(N_ITERS_REVISION):
                estimates = _load_Us_iteration(toy_name, setup_name, n_steps, iteration)
                for method_index, Us in enumerate(estimates):
                    if Us.shape != Us_true.shape:
                        raise ValueError(
                            f"U shape {tuple(Us.shape)} does not match ground truth {tuple(Us_true.shape)} for {toy_name}, "
                            f"{setup_name}, n_steps={n_steps}, iteration={iteration}, method={method_index}."
                        )
                    Us = Us.to(device=DEVICE, dtype=torch.float64)
                    Ks = get_Ks_from_Us(Us, verbose=False)
                    errors_U[iteration, layout_index, method_index] = (
                        torch.linalg.matrix_norm(Us[1:] - Us_true[1:], ord=2)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    errors_K[iteration, layout_index, method_index] = (
                        torch.linalg.matrix_norm(Ks - Ks_true, ord=2)
                        .detach()
                        .cpu()
                        .numpy()
                    )
    return errors_U, errors_K


def _get_TCLG_errors(toy_name: str) -> tuple[NDArray[np.float64], NDArray[np.bool]]:
    """Get G error-spectral-norm buffer and naive-estimate validity mask.

    Parameter
    ---------
    toy_name : str
        Toy-model rates name (`'schematic'` or `'adversarial'`).

    Returns
    -------
    errors_G : NDArray[np.float64]
        G error-spectral-norm buffer.
        Zeroth dimension indexes iterations 0-9,
        first dimension indexes observation budgets (elements of `N_STEPS_G`),
        second dimension indexes mirror descent (0) and naive inversion (1),
        and third dimension indexes lags 1-2.
    valid_G_naive : NDArray[np.bool]
        True where naive G estimates have finite, nonnegative entries and
        columns summing to one (rtol=1e-5, atol=1e-8, as in
        `check_column_stochastic_matrix`). Errors include invalid estimates.
        Zeroth dimension indexes iterations 0-9,
        first dimension indexes observation budgets (elements of `N_STEPS_G`),
        and second dimension indexes lags 1-3.
    """
    if toy_name not in TOY_NAMES:
        raise ValueError(f"Unrecognized `toy_name`: {toy_name}.")

    Gs_true = torch.load(
        DATA_DIR_ORIGINAL / toy_name / TRUE_GS_FN,
        map_location=DEVICE,
        weights_only=True,
    ).to(dtype=torch.float64)
    if (
        Gs_true.ndim != 3
        or Gs_true.shape[1] != Gs_true.shape[2]
        or len(Gs_true) <= N_LAGS_TRUNC_ORIGINAL
    ):
        raise ValueError(
            f"Ground-truth Gs must be a stack of square matrices covering lags 0 through {N_LAGS_TRUNC_ORIGINAL}."
        )

    shape = (N_ITERS_ORIGINAL, len(N_STEPS_G), 2, N_LAGS_TRUNC_ORIGINAL)
    errors_G: NDArray[np.float64] = np.empty(shape, dtype=np.float64)
    valid_G_naive: NDArray[np.bool] = np.empty(
        (N_ITERS_ORIGINAL, len(N_STEPS_G), N_LAGS_TRUNC_ORIGINAL),
        dtype=np.bool,
    )
    for sample_index, n_steps in enumerate(N_STEPS_G):
        for iteration in range(N_ITERS_ORIGINAL):
            estimates = _load_Gs_iteration(toy_name, n_steps, iteration)
            for method_index, Gs in enumerate(estimates):
                if (
                    Gs.ndim != 3
                    or Gs.shape[1:] != Gs_true.shape[1:]
                    or len(Gs) <= N_LAGS_TRUNC_ORIGINAL
                ):
                    raise ValueError(
                        f"G shape {tuple(Gs.shape)} must have state dimensions {tuple(Gs_true.shape[1:])}, "
                        f"covering lags 0 through {N_LAGS_TRUNC_ORIGINAL} for {toy_name}, "
                        f"n_steps={n_steps}, iteration={iteration}, method={method_index}."
                    )
                Gs = Gs.to(device=DEVICE, dtype=torch.float64)
                errors_G[iteration, sample_index, method_index] = (
                    torch.linalg.matrix_norm(
                        Gs[1 : N_LAGS_TRUNC_ORIGINAL + 1]
                        - Gs_true[1 : N_LAGS_TRUNC_ORIGINAL + 1],
                        ord=2,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                if method_index == 1:
                    naive_Gs = Gs[1 : N_LAGS_TRUNC_ORIGINAL + 1]
                    column_sums = naive_Gs.sum(dim=1)
                    valid_G_naive[iteration, sample_index] = (
                        (
                            torch.isfinite(naive_Gs).all(dim=(-2, -1))
                            & (naive_Gs >= 0).all(dim=(-2, -1))
                            & torch.isclose(
                                column_sums,
                                torch.ones_like(column_sums),
                                rtol=1e-5,
                                atol=1e-8,
                            ).all(dim=-1)
                        )
                        .detach()
                        .cpu()
                        .numpy()
                    )
    return errors_G, valid_G_naive


def make_figure(toy_name: str) -> Figure:
    """Create the benchmark figure for one toy model.

    Parameter
    ---------
    toy_name : str
        Toy-model rates name (`'schematic'` or `'adversarial'`).

    Returns
    -------
    matplotlib.figure.Figure
        Stationary-distribution, U-, and K-error curves with G-error scatter panels.
    """
    errors_lim_dist = _get_lim_dist_errors(toy_name)
    errors_U, errors_K = _get_NZUK_errors(toy_name)
    errors_G, valid_G_naive = _get_TCLG_errors(toy_name)

    fig = plt.figure(figsize=(6, 4.5))
    # Give the paired error panels and the G panels independent spacing.
    columns = fig.add_gridspec(1, 2, width_ratios=[2.6, 1.6], wspace=0.28)
    # Empty rows give the pi panels more room than the gap between U and K.
    gs_errors = columns[0, 0].subgridspec(
        5, 2, height_ratios=[3, 2.5, 5, 1.35, 5], wspace=0.15, hspace=0
    )
    gs_right = columns[0, 1].subgridspec(2, 1)
    panel_rows = (0, 2, 4)
    axes_left = [fig.add_subplot(gs_errors[row, 0]) for row in panel_rows]
    axes_middle = [
        fig.add_subplot(gs_errors[row, 1], sharey=axes_left[index])
        for index, row in enumerate(panel_rows)
    ]
    axes_right = [fig.add_subplot(gs_right[row, 0]) for row in range(2)]
    # Keep the ylabels at a fixed position independent of tick-label widths.
    label_x = axes_left[0].get_position().x0 - 0.015
    axes_left[0].set_title(r"$N/B=N$", fontsize=8, loc="center")
    axes_middle[0].set_title(r"$N/B=B$", fontsize=8, loc="center")
    for ax in axes_right:
        ax.set_box_aspect(1)
    style_axes(axes_left + axes_middle + axes_right, tick_size=8, spine_width=0.6)
    for ax in fig.axes:
        ax.tick_params(axis="y", which="both", labelrotation=0)
    for ax in axes_middle:
        ax.tick_params(axis="y", which="both", labelleft=False)
    for ax in axes_right:
        ax.tick_params(axis="y", which="both", labelrotation=90)

    n_iters = errors_lim_dist.shape[0]
    means_lim_dist = errors_lim_dist.mean(axis=0)
    ci_lim_dist = (
        student.ppf((1 + CI_PCT) / 2, n_iters - 1)
        * errors_lim_dist.std(axis=0, ddof=1)
        / np.sqrt(n_iters)
    )
    for setup_index, ax in enumerate((axes_left[0], axes_middle[0])):
        ax.plot(
            N_STEPS_LIM_DIST,
            means_lim_dist[setup_index],
            color="black",
            linewidth=1,
        )
        ax.fill_between(
            N_STEPS_LIM_DIST,
            np.maximum(0, means_lim_dist[setup_index] - ci_lim_dist[setup_index]),
            means_lim_dist[setup_index] + ci_lim_dist[setup_index],
            color="black",
            alpha=0.25,
        )
        ax.set_yscale("linear")
        ax.set_ylim(0, 0.15)
        ax.set_yticks([0.0, 0.1])
        ax.tick_params(axis="y", which="both", labelrotation=0)
        ax.set_xscale("linear")
        ax.set_xlim(64, 1024)
        ax.set_xticks([100, 500, 900])
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.set_xlabel(r"Observation time $N\tau$", fontsize=8)
    axes_left[0].set_ylabel(
        r"$\|\hat{\pi}-\pi\|_{\mathrm{TV}}$",
        fontsize=8,
        ha="center",
        va="center",
    )
    pi_bounds = axes_left[0].get_position()
    axes_left[0].yaxis.set_label_coords(
        label_x, (pi_bounds.y0 + pi_bounds.y1) / 2, transform=fig.transFigure
    )

    for errors, row, first_lag, mirror_color, naive_color in (
        (errors_U, 1, 1, "C1", "C2"),
        (errors_K, 2, 0, "C0", "C3"),
    ):
        n_iters = errors.shape[0]
        means = errors.mean(axis=0)
        ci = (
            student.ppf((1 + CI_PCT) / 2, n_iters - 1)
            * errors.std(axis=0, ddof=1)
            / np.sqrt(n_iters)
        )
        lags = np.arange(first_lag, first_lag + errors.shape[-1])
        for setup_index, ax in enumerate((axes_left[row], axes_middle[row])):
            for sample_index, linestyle in enumerate((":", "--")):
                layout_index = sample_index * len(SETUP_NAMES) + setup_index
                for method_index, color in enumerate((mirror_color, naive_color)):
                    ax.plot(
                        lags,
                        means[layout_index, method_index],
                        color=color,
                        linestyle=linestyle,
                        linewidth=1,
                    )
                    ax.fill_between(
                        lags,
                        np.maximum(
                            0,
                            means[layout_index, method_index]
                            - ci[layout_index, method_index],
                        ),
                        means[layout_index, method_index]
                        + ci[layout_index, method_index],
                        color=color,
                        alpha=0.25,
                    )
            ax.set_xlim(lags[0], lags[-1])
            ax.yaxis.set_major_locator(MultipleLocator(0.1))
            ax.xaxis.set_major_locator(MultipleLocator(1))
            if row == 2:
                ax.set_xlabel(r"Lag $n$", fontsize=8)
        axes_left[row].set_ylim(bottom=0)

    fig.text(
        label_x,
        (axes_left[1].get_position().y1 + axes_left[2].get_position().y0) / 2,
        "Estimation-error spectral norm",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8,
    )

    for ax, name, colors in (
        (axes_left[1], "U", ("C1", "C2")),
        (axes_left[2], "K", ("C0", "C3")),
    ):
        ax.legend(
            handles=[
                Patch(
                    facecolor=color,
                    label=rf"$\{accent}{{{name}}}^{{(n)}}$",
                )
                for accent, color in zip(("hat", "tilde"), colors)
            ],
            loc="upper center",
            ncol=2,
            fontsize=6,
            frameon=False,
            handlelength=1.0,
            handletextpad=0.3,
        )

    for n_steps, linestyle, location in zip(
        N_STEPS_U, (":", "--"), ("upper left", "lower right")
    ):
        legend = axes_middle[1].legend(
            handles=[
                (
                    Patch(facecolor="black", edgecolor="none", alpha=0.25),
                    Line2D([], [], color="black", linestyle=linestyle, linewidth=1),
                )
            ],
            labels=[f"$N={n_steps}$\n(0.95 CI)"],
            handler_map={tuple: HandlerTuple(ndivide=1)},
            loc=location,
            borderaxespad=0.1,
            fontsize=6,
            frameon=False,
            handlelength=1.0,
            handletextpad=0.3,
        )
        if location == "upper left":
            axes_middle[1].add_artist(legend)

    for ax, lag in zip(axes_right, (2, 3)):
        for sample_index, color in enumerate(("darkolivegreen", "C6")):
            valid = valid_G_naive[:, sample_index, lag - 1]
            for mask, marker in ((valid, "o"), (~valid, "x")):
                ax.scatter(
                    errors_G[mask, sample_index, 1, lag - 1],
                    errors_G[mask, sample_index, 0, lag - 1],
                    color=color,
                    facecolors="none" if marker == "o" else color,
                    marker=marker,
                    s=14,
                    linewidths=0.6,
                )
        lag_errors = errors_G[..., lag - 1]
        limits = (lag_errors.min() / 1.1, lag_errors.max() * 1.1)
        ax.plot(limits, limits, "k--", linewidth=0.6, zorder=0)
        ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(numticks=4))
            axis.set_minor_locator(LogLocator(subs="auto", numticks=12))
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(rf"$\|\tilde{{G}}^{{({lag})}}-G^{{({lag})}}\|_2$", fontsize=8)
        ax.set_ylabel(rf"$\|\hat{{G}}^{{({lag})}}-G^{{({lag})}}\|_2$", fontsize=8)

    sample_legend = axes_right[0].legend(
        handles=[
            Patch(facecolor=color, label=rf"$N=10^{{{int(np.log10(n_steps))}}}$")
            for n_steps, color in zip(N_STEPS_G, ("darkolivegreen", "C6"))
        ],
        loc="upper left",
        bbox_to_anchor=(0, 0.99),
        fontsize=6,
        frameon=False,
        handlelength=0.8,
        handletextpad=0.5,
    )
    axes_right[0].add_artist(sample_legend)
    axes_right[0].legend(
        handles=[
            Line2D(
                [],
                [],
                color="black",
                linestyle="none",
                marker=marker,
                markerfacecolor="none",
                markersize=4,
                markeredgewidth=0.6,
                label=label,
            )
            for marker, label in (
                ("x", r"$\tilde{G}^{(n)}$ invalid"),
                ("o", r"$\tilde{G}^{(n)}$ valid"),
            )
        ],
        loc="lower right",
        fontsize=6,
        frameon=False,
        handlelength=0.8,
        handletextpad=0.5,
    )

    fig.align_ylabels(axes_right)

    # Match the pi ylabel clearance to the right column's label padding.
    fig.draw_without_rendering()
    label_gap = axes_right[0].yaxis.labelpad / (72 * fig.get_figwidth())
    tick_left = min(
        artist_bbox_in_figure(fig, label).x0
        for label in axes_left[0].get_yticklabels()
        if label.get_visible()
    )
    width_reduction = (
        artist_bbox_in_figure(fig, axes_left[0].yaxis.label).x1 + label_gap - tick_left
    ) / 2
    # Keep the gap between error columns and their combined right edge fixed.
    for axes, shift in (
        (axes_left, 2 * width_reduction),
        (axes_middle, width_reduction),
    ):
        for ax in axes:
            bounds = ax.get_position()
            ax.set_position(
                (
                    bounds.x0 + shift,
                    bounds.y0,
                    bounds.width - width_reduction,
                    bounds.height,
                )
            )

    # Keep the upper G panel at the heading tops; position the lower one separately.
    heading_top = max(
        artist_bbox_in_figure(fig, ax.title).y1 for ax in (axes_left[0], axes_middle[0])
    )
    right_bounds = axes_right[0].get_position(original=True)
    panel_height = right_bounds.width * fig.get_figwidth() / fig.get_figheight()
    for ax, bottom in zip(
        axes_right,
        (heading_top - panel_height, axes_middle[2].get_position().y0),
    ):
        ax.set_position(
            (
                right_bounds.x0,
                bottom,
                right_bounds.width,
                panel_height,
            )
        )

    # Align the visible centers of the bottom-row xlabels.
    fig.draw_without_rendering()
    center_xlabel = artist_bbox_in_figure(fig, axes_middle[2].xaxis.label)
    right_xlabel = artist_bbox_in_figure(fig, axes_right[1].xaxis.label)
    shift = (
        center_xlabel.y0 + center_xlabel.y1 - right_xlabel.y0 - right_xlabel.y1
    ) / 2
    bounds = axes_right[1].get_position()
    axes_right[1].set_position(
        (bounds.x0, bounds.y0 + shift, bounds.width, bounds.height)
    )

    # Give (a) and (b) a shared position independent of the ylabels.
    fig.draw_without_rendering()
    heading_bounds = artist_bbox_in_figure(fig, axes_left[0].title)
    annotation_y = (heading_bounds.y0 + heading_bounds.y1) / 2 + 0.015
    annotation_x = 0.10
    annotations = (
        (annotation_x, annotation_y, "(a)"),
        (annotation_x, axes_left[1].get_position().y1 + 0.015, "(b)"),
        (
            artist_bbox_in_figure(fig, axes_right[0].yaxis.label).x0 - 0.01,
            annotation_y,
            "(c)",
        ),
    )
    for x, y, label in annotations:
        fig.text(
            x,
            y,
            label,
            ha="left" if label == "(c)" else "center",
            va="center",
            fontsize=8,
        )
    return fig


if __name__ == "__main__":
    apply_plot_style(r"\usepackage{amsfonts,amssymb}")
    for toy_name in TOY_NAMES:
        fig = make_figure(toy_name)
        fig.savefig(RES_DIR_REVISION / FIG_FNS[toy_name], bbox_inches="tight")
        plt.close(fig)
