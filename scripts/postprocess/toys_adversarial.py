"""scripts/postprocess/toys_adversarial.py

Draw adversarial four-state toy figure without separation of timescales.
This script takes about 30 s to run.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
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
from utils import apply_plot_style, artist_bbox_in_figure, bbox_center, style_axes

from gmex.utils import get_data_dir, get_results_dir

### CONFIGURATIONS ###
N_STEPS = [int(1e2), int(1e3), int(1e4), int(1e5), int(1e6)]
N_LAGS_TRUNC = 3
CI_PCT = 0.95
N_REPS = 10

DATA_DIR = get_data_dir() / "toys_original"
RES_DIR = get_results_dir() / "toys_original"
ADVERSARIAL_EXAMPLE_FN = "adversarial.pdf"


def make_figure(
    summary: ToySummary,
    n_steps: list[int],
    n_lags_trunc: int,
    ci_pct: float,
    n_reps: int,
) -> Figure:
    """Draw adversarial toy figure.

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
        Figure with layout adjustments applied.
    """
    ci_multiplier = -student.ppf(0.5 - ci_pct / 2.0, n_reps - 1).item()
    top_column_wspace = 0.3
    middle_column_wspace = 0.6
    bottom_column_wspace = 0.6
    panel_label_style = {"fontsize": 8, "ha": "center", "va": "center"}

    trace = summary["trace"]
    nmacro = summary["nmacro"]
    err_U_means = summary["err_U_means"]
    err_U_stderrs = summary["err_U_stderrs"]
    err_G_means = summary["err_G_means"]
    err_G_stderrs = summary["err_G_stderrs"]
    err_K_means = summary["err_K_means"]
    err_K_stderrs = summary["err_K_stderrs"]

    fig = plt.figure(figsize=(6, 5.25))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1])
    gs_top = gs[0].subgridspec(
        1, 2, width_ratios=[1.25, 2.05], wspace=top_column_wspace
    )
    gs_middle = gs[1].subgridspec(
        1, 3, width_ratios=[10, 9, 10], wspace=middle_column_wspace
    )
    gs_bottom = gs[2].subgridspec(
        1, 3, width_ratios=[1, 1, 1], wspace=bottom_column_wspace
    )

    ax_top_left = fig.add_subplot(gs_top[0, 0])
    ax_top_right = fig.add_subplot(gs_top[0, 1])
    ax_middle_left = fig.add_subplot(gs_middle[0, 0])
    ax_middle_center = fig.add_subplot(gs_middle[0, 1])
    ax_middle_right = fig.add_subplot(gs_middle[0, 2], sharey=ax_middle_left)
    ax_bottom_left = fig.add_subplot(gs_bottom[0, 0])
    ax_bottom_center = fig.add_subplot(gs_bottom[0, 1], sharey=ax_bottom_left)
    ax_bottom_right = fig.add_subplot(gs_bottom[0, 2], sharey=ax_bottom_left)

    axes = [
        ax_top_left,
        ax_top_right,
        ax_middle_left,
        ax_middle_center,
        ax_middle_right,
        ax_bottom_left,
        ax_bottom_center,
        ax_bottom_right,
    ]
    style_axes(axes, tick_size=8, spine_width=0.6)
    fig.subplots_adjust(hspace=0.5)

    cycle = draw_cycle(
        ax_top_left,
        ("1", "1", "1", "1"),
        (r"$1/2$", r"$1/2$", r"$1/2$", r"$1/2$"),
    )
    top_outer_rate_label = cycle.top_rate_label

    ax_top_right.plot(trace, c="k")
    ax_top_right.set_xlim(0, 100)
    ax_top_right.set_xlabel("Time", fontsize=8)
    ax_top_right.set_ylabel("Macrostate", fontsize=8)
    ax_top_right.set_xticks(np.arange(11) * 10)
    ax_top_right.set_yticks(np.arange(nmacro))
    ax_top_right.yaxis.tick_right()
    ax_top_right.set_yticklabels([r"$\mu_1$", r"$\mu_2$", r"$\{\mu_3,\mu_4\}$"])

    plot_operator_panels(
        (ax_middle_left, ax_middle_center, ax_middle_right), summary, n_lags_trunc
    )

    # Measure labels once, then calculate each top panel's final rectangle.
    fig.draw_without_rendering()
    scaled_cycle_bounds = fit_cycle_bounds(fig, ax_top_left, ax_top_right, cycle)
    trace_tick_right = max(
        artist_bbox_in_figure(fig, ticklabel).x1
        for ticklabel in ax_top_right.get_yticklabels()
        if ticklabel.get_visible()
    )
    right_axes_edge = ax_bottom_right.get_position().x1
    reference_trace_bounds = trace_reference_bounds(
        scaled_cycle_bounds,
        ax_top_right.get_position(),
        trace_tick_right,
        right_axes_edge,
        top_column_wspace,
    )
    cycle_bounds = aligned_cycle_bounds(
        fig, ax_top_left, cycle, scaled_cycle_bounds, ax_middle_left
    )
    # The final gap uses the trace width after reserving the original cycle gap.
    final_gap = (
        top_column_wspace * (cycle_bounds.width + reference_trace_bounds.width) / 2
    )
    trace_left = cycle_bounds.x1 + final_gap
    trace_bounds = Bbox.from_bounds(
        trace_left,
        reference_trace_bounds.y0,
        reference_trace_bounds.x1 - trace_left,
        reference_trace_bounds.height,
    )
    ax_top_left.set_position(cycle_bounds)
    ax_top_right.set_position(trace_bounds)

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
        ("$n=1$\n(0.95 CI)", "$n=2$\n(0.95 CI)", "$n=3$\n(0.95 CI)"),
    )
    ax_bottom_right.set_xlim(n_steps[0], n_steps[-1])
    ax_bottom_right.set_xticks(n_steps)
    ax_bottom_right.set_xlabel(r"Observation time $N\tau$", fontsize=8)
    ax_bottom_right.set_ylabel(r"$\|\hat{G}^{(n)}-G^{(n)}\|_2$", fontsize=8)
    fig.draw_without_rendering()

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

    fig.draw_without_rendering()
    inv_fig = fig.transFigure.inverted()

    panel_a_x = ylabel_x(fig, ax_middle_left)
    panel_a_y = bbox_center(
        top_outer_rate_label.get_window_extent().transformed(inv_fig)
    )[1]
    panel_b_x = ylabel_x(fig, ax_middle_center)
    panel_b_y = panel_a_y
    panel_c_x = panel_a_x
    panel_c_y = top_ytick_y(fig, ax_middle_left)
    panel_d_x = panel_b_x
    panel_d_y = panel_c_y
    panel_e_x = ylabel_x(fig, ax_middle_right)
    panel_e_y = panel_d_y
    panel_f_x = panel_c_x
    panel_f_y = top_ytick_y(fig, ax_bottom_left)
    panel_g_x = panel_d_x
    panel_g_y = top_ytick_y(fig, ax_bottom_center)
    panel_h_x = panel_e_x
    panel_h_y = top_ytick_y(fig, ax_bottom_right)

    fig.text(panel_a_x, panel_a_y, "(a)", fontdict=panel_label_style)
    fig.text(panel_b_x, panel_b_y, "(b)", fontdict=panel_label_style)
    fig.text(panel_c_x, panel_c_y, "(c)", fontdict=panel_label_style)
    fig.text(panel_d_x, panel_d_y, "(d)", fontdict=panel_label_style)
    fig.text(panel_e_x, panel_e_y, "(e)", fontdict=panel_label_style)
    fig.text(panel_f_x, panel_f_y, "(f)", fontdict=panel_label_style)
    fig.text(panel_g_x, panel_g_y, "(g)", fontdict=panel_label_style)
    fig.text(panel_h_x, panel_h_y, "(h)", fontdict=panel_label_style)

    return fig


def main() -> None:
    """Load the adversarial toy results and save the figure."""
    apply_plot_style(r"\usepackage{amsfonts,amssymb}")
    summary = load_toy_summary(
        DATA_DIR / "adversarial", RES_DIR / "adversarial", N_STEPS, N_LAGS_TRUNC, N_REPS
    )
    fig = make_figure(summary, N_STEPS, N_LAGS_TRUNC, CI_PCT, N_REPS)
    fig.savefig(RES_DIR / ADVERSARIAL_EXAMPLE_FN, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
