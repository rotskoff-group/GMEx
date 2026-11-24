"""scripts/postprocess/key_figure.py

Create the key figure with a simulated trajectory and optimization schematic.
"""

### IMPORTS ###
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from utils import (
    apply_plot_style,
    draw_optimization_landscape,
    style_axes,
)

from gmex.markov_process import GillespieMJP
from gmex.nakajima_zwanzig import DiscreteTimeGroundTruthNZGME
from gmex.utils import (
    check_column_stochastic_matrix,
    coarsen_states,
    fixed_timestep_resample,
    get_results_dir,
)

### CONFIGURATIONS ###
RES_DIR = get_results_dir()
FIG_FN = "key-figure.pdf"
SEED = 42
GROUPS = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
N_JUMPS = 30
N_SAMPLES = 1000
MAX_LAG = 9
KERNEL_DT = 1.0  # independent of the dense sampling used to display observation noise
FORWARD_RATES = (0.04, 1.0, 2.0)
REVERSE_RATE = 0.02
MODE_SWITCH_RATE = 0.02
MACROSTATE_COUPLINGS = (0.0, 0.04, 0.08)  # symmetric additions on pairs 0-1, 1-2, 2-0
SPINE_WIDTH = 0.6  # match the toy schematic and benchmark figures
SQUARE_INSET_GAP = 0.09
SQUARE_INSET_SIZE = (1 - 3 * SQUARE_INSET_GAP) / 2


### HELPERS ###
def _make_process() -> GillespieMJP:
    """Create nine microstates with three hidden kinetic modes per macrostate.

    Returns
    -------
    gmex.markov_process.GillespieMJP
        Driven macrostate cycles with slowly switching kinetic modes
        and unequal couplings between macrostates.
    """
    rates = torch.zeros((9, 9), dtype=torch.float64)
    for macrostate, group in enumerate(GROUPS):
        for mode, state in enumerate(group):
            rates[state, group] = MODE_SWITCH_RATE
            rates[state, state] = 0.0
            rates[state, GROUPS[(macrostate + 1) % 3][mode]] = (
                FORWARD_RATES[mode] + MACROSTATE_COUPLINGS[macrostate]
            )
            rates[state, GROUPS[(macrostate - 1) % 3][mode]] = (
                REVERSE_RATE + MACROSTATE_COUPLINGS[(macrostate - 1) % 3]
            )
    mjp = GillespieMJP(device="cpu")
    mjp.parameterize_from_rates(rates)
    return mjp


def _get_analytical_operators(mjp: GillespieMJP) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute analytical kernels and validate the corresponding TCL propagators.

    Parameter
    ---------
    mjp : gmex.markov_process.GillespieMJP
        Process underlying the displayed macrostate trajectory.

    Returns
    -------
    kernels : torch.Tensor
        Memory kernels for delay indices zero through `MAX_LAG`.
    propagators : torch.Tensor
        Column-stochastic TCL matrices for steps one through `MAX_LAG`.
    """
    model = DiscreteTimeGroundTruthNZGME(mjp, GROUPS)
    transition = torch.linalg.matrix_exp(KERNEL_DT * mjp.transition_rate_matrix())
    transfers = torch.stack(
        [model.get_U_dtgme(transition, lag) for lag in range(MAX_LAG + 1)]
    )
    kernels = torch.stack(
        [model.get_K_dtgme(transition, lag) for lag in range(MAX_LAG + 1)]
    )
    propagators = torch.linalg.solve(transfers[:-1].mT, transfers[1:].mT).mT
    for lag, propagator in enumerate(propagators, start=1):
        check_column_stochastic_matrix(
            propagator,
            name=f"Analytical TCL propagator at lag {lag}",
            rtol=1e-10,
            atol=1e-12,
        )
    return kernels, propagators


def _create_data_insets(ax_top: Axes, ax_left: Axes) -> tuple[Axes, Axes, Axes]:
    """Create the time-series and operator insets with their panel captions.

    Parameters
    ----------
    ax_top : matplotlib.axes.Axes
        Full-width top panel containing the trajectory.
    ax_left : matplotlib.axes.Axes
        Lower-left panel containing the two square operator plots.

    Returns
    -------
    tuple[matplotlib.axes.Axes, matplotlib.axes.Axes, matplotlib.axes.Axes]
        Kernel, TCL, and trajectory insets.
    """
    gap = SQUARE_INSET_GAP
    aspect = ax_left.bbox.width / ax_left.bbox.height
    height = SQUARE_INSET_SIZE * aspect
    bottom = 0.89 - height
    trace_height = SQUARE_INSET_SIZE * ax_left.bbox.width / ax_top.bbox.height
    captions = (
        (
            ax_top,
            (0.735, 0.78),
            "Nonequilibrium, non-Markovian\ndynamics from\nexperiment or simulation",
            "center",
        ),
        (
            ax_left,
            (0.42, bottom / 2),
            "Generalized master\nequations with optimal\nmemory kernels\nand propagators",
            "center",
        ),
    )
    for ax, (x, y), caption, alignment in captions:
        ax.text(
            x,
            y,
            caption,
            transform=ax.transAxes,
            fontsize=12,
            ha="center",
            va=alignment,
        )
    insets = [
        panel.inset_axes(bounds)
        for panel, bounds in (
            (ax_left, (gap, bottom, SQUARE_INSET_SIZE, height)),
            (ax_left, (SQUARE_INSET_SIZE + 2 * gap, bottom, SQUARE_INSET_SIZE, height)),
            (ax_top, (0.51, 0.42 - trace_height / 2, 0.45, trace_height)),
        )
    ]
    style_axes(insets, spine_width=SPINE_WIDTH)
    for inset in insets:
        inset.set(xticks=[], yticks=[])
        inset.spines[:].set_visible(True)
        inset.grid(False, which="both")
        inset.minorticks_off()
    for inset in insets[:2]:
        inset.set_box_aspect(1)
    return insets[0], insets[1], insets[2]


def _draw_trajectory_panel(ax: Axes, mjp: GillespieMJP) -> None:
    """Simulate nine microstates and plot their noisy three-state observation.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Inset receiving the trajectory and observation noise.
    mjp : gmex.markov_process.GillespieMJP
        Nine-state process shared with the analytical kernel panel.
    """
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(SEED)
        jump_times, microstates = mjp.sample(N_JUMPS)
    macrostates = coarsen_states(microstates, GROUPS)
    timestep = jump_times[-1].item() / N_SAMPLES
    times, sampled_states = fixed_timestep_resample(
        jump_times,
        macrostates,
        timestep=timestep,
        return_transition_cts=False,
    )
    noise = np.random.default_rng(SEED).normal(scale=0.25, size=len(times))

    ax.plot(times.numpy(), sampled_states.numpy() + noise, c="k", alpha=0.25, zorder=1)
    ax.step(jump_times.numpy(), macrostates.numpy(), where="post", c="k", zorder=2)
    ax.set(xlim=(0, jump_times[-1].item()), ylim=(-0.9, 2.9), xticks=[], yticks=[])


def _draw_operator_insets(
    axes: tuple[Axes, Axes], kernels: torch.Tensor, propagators: torch.Tensor
) -> None:
    """Plot analytical kernel and TCL elements with their annotations.

    Parameters
    ----------
    axes : tuple[matplotlib.axes.Axes, matplotlib.axes.Axes]
        Kernel and TCL square insets.
    kernels : torch.Tensor
        Analytical kernels for delay indices zero through `MAX_LAG`.
    propagators : torch.Tensor
        Validated TCL matrices for steps one through `MAX_LAG`.
    """
    for ax, values, start, symbol in (
        (axes[0], kernels, 0, "K"),
        (axes[1], propagators, 1, "G"),
    ):
        lags = np.arange(start, start + len(values))
        ax.plot(lags, values.flatten(1).numpy(), c="C0", linewidth=0.5)
        ax.set_xlim(lags[0], lags[-1])
        ax.text(
            0.5,
            0.5,
            rf"$\hat{{{symbol}}}^{{(n)}}_{{ij}}$",
            transform=ax.transAxes,
            fontsize=12,
            ha="center",
            va="center",
        )
    axes[1].set_ylim(0, 1)


def _draw_optimization_panel(ax: Axes) -> None:
    """Draw the caption and simplified optimization landscape.

    Parameter
    ---------
    ax : matplotlib.axes.Axes
        Lower-right panel receiving the landscape.
    """
    ax.text(
        0.5,
        0.7435735959879797,  # preserve its position independently of the GME caption
        "Physically constrained\nlikelihood maximization",
        transform=ax.transAxes,
        fontsize=12,
        ha="center",
        va="top",
    )
    landscape = ax.inset_axes((0, -0.1, 1, 1))
    landscape.set_axis_off()
    draw_optimization_landscape(landscape)


def make_figure() -> Figure:
    """Create a square layout with dashed, notched panel dividers.

    Returns
    -------
    matplotlib.figure.Figure
        A full-width top trajectory panel above lower GME and optimization panels.
        Notches indicate clockwise flow downward, leftward, then upward.
    """
    fig, panels = plt.subplot_mosaic(
        "AA;BC",
        figsize=(6.5, 6.5),
        gridspec_kw={"height_ratios": (1, 1), "width_ratios": (6, 5)},
    )
    fig.subplots_adjust(
        left=0.05, right=0.95, bottom=0.05, top=0.95, wspace=0, hspace=0
    )
    ax_top, ax_left, ax_right = panels["A"], panels["B"], panels["C"]
    style_axes(fig.axes, spine_width=SPINE_WIDTH)

    for ax, outer_spines in (
        (ax_top, ("left", "right", "top")),
        (ax_left, ("left", "bottom")),
        (ax_right, ("right", "bottom")),
    ):
        ax.set(xticks=[], yticks=[])
        ax.grid(False, which="both")
        ax.spines[:].set_visible(False)
        ax.spines[list(outer_spines)].set_visible(True)

    ax_K, ax_G, ax_trace = _create_data_insets(ax_top, ax_left)
    mjp = _make_process()
    kernels, propagators = _get_analytical_operators(mjp)
    _draw_trajectory_panel(ax_trace, mjp)
    _draw_operator_insets((ax_K, ax_G), kernels, propagators)
    _draw_optimization_panel(ax_right)

    notch_y = 0.15
    notch_x = notch_y * ax_left.bbox.height / ax_left.bbox.width
    right_notch_x = notch_y * ax_right.bbox.height / ax_right.bbox.width
    horizontal_positions = (0, 0.5 - notch_x, 0.5, 0.5 + notch_x, 1)
    right_horizontal_positions = (0, 0.5 - right_notch_x, 0.5, 0.5 + right_notch_x, 1)
    left_notch_y = 0.23
    vertical_positions = (
        0,
        left_notch_y - notch_y,
        left_notch_y,
        left_notch_y + notch_y,
        1,
    )
    for ax, xs, ys in (
        (ax_left, (1, 1, 1 - notch_x, 1, 1), vertical_positions),
        (ax_left, horizontal_positions, (1, 1, 1 + notch_y, 1, 1)),
        (ax_right, right_horizontal_positions, (1, 1, 1 - notch_y, 1, 1)),
    ):
        # Draw above all panels so neighboring axes do not cover the notches.
        fig.add_artist(
            Line2D(
                xs,
                ys,
                transform=ax.transAxes,
                color=ax.spines["top"].get_edgecolor(),
                linewidth=ax.spines["top"].get_linewidth(),
                linestyle="--",
                clip_on=False,
            )
        )
    return fig


if __name__ == "__main__":
    apply_plot_style(r"\usepackage{amsfonts,amssymb}")
    fig = make_figure()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RES_DIR / FIG_FN)
    plt.close(fig)
