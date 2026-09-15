"""scripts/postprocess/CFTR.py

Analyze DTGME models of CFTR FRET traces from
J. Levring, D.S. Terry, Z. Kilic, G. Fitzgerald, S.C. Blanchard, and J. Chen,
CFTR function, pathology, and pharmacology at single-molecule resolution,
Nature 616, 606 (2023).
Traces are coarse-grained to the paper's idealized efficiencies.
This script takes about 5 min to run.
"""

### IMPORTS ###
import json
import os
from dataclasses import dataclass
from math import ceil

import lightning as L
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import ArrayLike
from scipy.stats import norm
from tqdm import tqdm
from utils import (
    apply_plot_style,
    artist_bbox_in_figure,
    matching_paths,
    style_axes,
)

from gmex.markov_process import MarkovChain
from gmex.nakajima_zwanzig import TransferMatrixNZGME, get_Ks_from_Us
from gmex.utils import get_bootstrap_curve_CI, get_data_dir, get_results_dir

### CONFIGURATIONS ###
DATA_DIR = get_data_dir() / "CFTR"  # directory in which data are saved
RES_DIR = get_results_dir() / "CFTR"  # directory for saving results
MAIN_RES_GS_FN = "CFTR-L2-TCL-Gs.pt"  # filename of saved mean TCL-GME-DT propagators
MAIN_RES_US_FN = "CFTR-L40-NZ-Us.pt"  # filename of saved mean transition matrices
BOOTSTRAP_DIR = "bootstraps"  # directory for saving bootstrap results
BOOTSTRAP_GS_FN = (
    "CFTR-L2-TCL-Gs-BS*.pt"  # filename of saved bootstrap TCL-GME-DT propagators
)
BOOTSTRAP_US_FN = (
    "CFTR-L16-NZ-Us-BS*.pt"  # filename of saved bootstrap transition matrices
)
# filename for experimental solvent-exchange curves from Fig. 3(a) of Levring et al.
SOLVENTX_EXPT_FN = DATA_DIR / "Levring-Fig-3a-lower-panel.xlsx"
TAU_EXCHANGE = 0.115  # mixing timescale in imaging chamber in s
MIXING_TIME = TAU_EXCHANGE * np.log(20)  # time to exchange 0.95 of solvent
NPATCHES_SOLVENTX = 42  # number of patches used for solvent-exchange curves
NSTEPS_RELAX = 1500  # we integrate full relaxations for 150 s
# filename for ATP turnover rates from Fig. 4(c) of Levring et al.
ATPASE_RATES_FN = DATA_DIR / "Levring-Fig-4c.csv"

# filename for solvent-exchange curves in panel (e)
SOLVENTX_CURVES_FN = "solvent-exchange-model-curves.json"
# filename for full model-based relaxation curves in panel (f)
RELAXATION_FN = "model-low-FRET-relaxations.json"
# filename for irreversibility measurements
IRREVERSIBILITY_FN = "irreversibilities.csv"
# filename for CFTR figure without ribbons in panel (a)
FIG_FN = "CFTR-fig-no-ribbon.pdf"

SEED = 42  # randomization seed for bootstrapping
CI_PCT = 0.95  # confidence-interval width
DT = 0.1  # data are sampled every 0.1 s
RESAMPLING = 1  # we want a 0.1 s timestep
N_LAGS_TOTAL = 40  # total number of kernels
N_LAGS_TRUNC = 16  # kernels vanish by a lag of 16
WT_EXPTS = ["WT_3mM_ATP", "WT_3mM_ATP_10uM_GLPG1837"]
G551D_EXPTS = ["G551D_3mM_ATP", "G551D_3mM_ATP_10uM_GLPG1837"]
L927P_EXPTS = ["L927P_3mM_ATP", "L927P_3mM_ATP_10uM_GLPG1837"]
MUT_EXPTS = G551D_EXPTS + L927P_EXPTS
EXPTS = WT_EXPTS + MUT_EXPTS
WT_APO_DIR = WT_EXPTS[0]


@dataclass
class _FigureAxes:
    """Axes grouped by their roles in the CFTR figure.

    Parameters
    ----------
    structure : matplotlib.axes.Axes
        Structural illustration spanning the first two rows.
    traces : tuple[matplotlib.axes.Axes, matplotlib.axes.Axes]
        Wild-type and mutant example traces.
    rates : tuple[matplotlib.axes.Axes, matplotlib.axes.Axes, matplotlib.axes.Axes]
        ATP turnover, MSM irreversibility, and GME irreversibility.
    kernels : tuple[matplotlib.axes.Axes, matplotlib.axes.Axes]
        Apo and GLPG1837 kernel panels.
    solvent_exchange : matplotlib.axes.Axes
        Solvent-exchange curves.
    relaxations : tuple[matplotlib.axes.Axes, matplotlib.axes.Axes, matplotlib.axes.Axes]
        WT, G551D, and L927P relaxation panels.
    """

    structure: Axes
    traces: tuple[Axes, Axes]
    rates: tuple[Axes, Axes, Axes]
    kernels: tuple[Axes, Axes]
    solvent_exchange: Axes
    relaxations: tuple[Axes, Axes, Axes]


def _create_axes() -> tuple[Figure, _FigureAxes]:
    """Create the CFTR panels and apply their fixed layout offsets.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure with the manuscript dimensions.
    axes : _FigureAxes
        Named panel axes, including the original shared-axis relationships.
    """
    fig = plt.figure(figsize=(6, 7))
    outer = fig.add_gridspec(nrows=4, ncols=1, height_ratios=[1.5, 1.75, 1.5, 1.5])

    # top two rows: merged left panel, with row-specific right panels
    gs_r12 = outer[:2].subgridspec(
        2, 4, width_ratios=[3, 2, 2, 2], hspace=0.5, wspace=0.2
    )
    ax_structure = fig.add_subplot(gs_r12[:, 0])

    # upper-right panel split vertically into 2 equal axes with shared x
    gs_r1_12_split = gs_r12[0, 1:].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.2)
    ax_trace_wt = fig.add_subplot(gs_r1_12_split[0, 0])
    ax_trace_mutant = fig.add_subplot(gs_r1_12_split[1, 0], sharex=ax_trace_wt)
    ax_trace_wt.tick_params(labelbottom=False)

    # middle row
    gs_r2_123 = gs_r12[1, 1:].subgridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.75)
    ax_turnover = fig.add_subplot(gs_r2_123[0, 0])
    ax_msm_epr = fig.add_subplot(gs_r2_123[0, 1])
    ax_gme_epr = fig.add_subplot(gs_r2_123[0, 2])

    # ground row
    gs_r3 = outer[2].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.3)
    gs_r3_01_split = gs_r3[0, 0].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.2)
    ax_kernel_apo = fig.add_subplot(gs_r3_01_split[0, 0])
    ax_kernel_glpg = fig.add_subplot(gs_r3_01_split[1, 0])
    ax_solvent = fig.add_subplot(gs_r3[0, 1])
    ax_kernel_apo.tick_params(labelbottom=False)

    # basement row
    gs_r4 = outer[3].subgridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.125)
    ax_relax_wt = fig.add_subplot(gs_r4[0, 0])
    ax_relax_g551d = fig.add_subplot(gs_r4[0, 1], sharey=ax_relax_wt)
    ax_relax_l927p = fig.add_subplot(gs_r4[0, 2], sharey=ax_relax_wt)
    ax_relax_g551d.tick_params(labelleft=False)
    ax_relax_l927p.tick_params(labelleft=False)

    style_axes(fig.axes)
    ax_structure.set_axis_off()
    fig.subplots_adjust(hspace=0.5)

    # Apply fixed offsets before drawing any panel contents.
    panel_a_gap = ax_trace_wt.get_position().x0 - ax_structure.get_position().x1
    left_shift = panel_a_gap / 3
    for ax in [ax_trace_wt, ax_trace_mutant]:
        pos = ax.get_position()
        ax.set_position(
            (pos.x0 - left_shift, pos.y0, pos.width + left_shift, pos.height)
        )
    for ax in [ax_turnover, ax_msm_epr, ax_gme_epr]:
        pos = ax.get_position()
        x_shift = left_shift if ax is ax_turnover else 0.0
        ax.set_position((pos.x0 - x_shift, pos.y0 + 0.005, pos.width, pos.height))

    return fig, _FigureAxes(
        structure=ax_structure,
        traces=(ax_trace_wt, ax_trace_mutant),
        rates=(ax_turnover, ax_msm_epr, ax_gme_epr),
        kernels=(ax_kernel_apo, ax_kernel_glpg),
        solvent_exchange=ax_solvent,
        relaxations=(ax_relax_wt, ax_relax_g551d, ax_relax_l927p),
    )


def _plot_condition_bars(
    ax: Axes,
    means: ArrayLike,
    errors: ArrayLike,
    color: str,
    error_color: str | None = None,
) -> None:
    """Draw paired apo and GLPG1837 bars for the two CFTR mutants.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes on which to draw the paired bars.
    means, errors : array_like
        Four bar heights and their symmetric or asymmetric error widths.
    color : str
        Color for the translucent bars and hatched outlines.
    error_color : str or None, optional
        Explicit error-bar color; use Matplotlib's default when omitted.
    """
    bar_width = 0.35
    group_x = np.array([0, 1])
    bar_x = np.array(
        [
            group_x[0] - bar_width / 2,
            group_x[0] + bar_width / 2,
            group_x[1] - bar_width / 2,
            group_x[1] + bar_width / 2,
        ]
    )
    error_style: dict[str, float | str] = {"elinewidth": 0.5, "capthick": 0.5}
    if error_color is not None:
        error_style["ecolor"] = error_color
    bars = ax.bar(
        bar_x,
        means,
        yerr=errors,
        width=bar_width,
        facecolor=to_rgba(color, 0.25),
        edgecolor=color,
        linewidth=0.5,
        capsize=3,
        error_kw=error_style,
    )
    ax.bar(
        bar_x[[1, 3]],
        np.asarray(means)[[1, 3]],
        width=bar_width,
        facecolor="none",
        edgecolor=color,
        linewidth=0.5,
        hatch="////",
        zorder=bars[0].get_zorder() + 0.1,
    )
    ax.set_xticks(group_x)
    ax.set_xticklabels(["G551D", "L927P"])


def _plot_curve_band(
    ax: Axes,
    times: ArrayLike,
    means: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    color: str,
    linestyle: str | None = None,
) -> None:
    """Draw a mean curve followed by its confidence band.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes on which to draw the curve.
    times : array_like
        Time coordinates shared by the mean and confidence bounds.
    means, lower, upper : array_like
        Mean values and lower and upper confidence bounds.
    color : str
        Color shared by the curve and confidence band.
    linestyle : str or None, optional
        Explicit line style; preserve the active style's default when omitted.
    """
    if linestyle is None:
        ax.plot(times, means, c=color)
    else:
        ax.plot(times, means, c=color, linestyle=linestyle)
    ax.fill_between(times, lower, upper, color=color, alpha=0.25)


def _plot_relaxation_panel(
    ax: Axes,
    times: ArrayLike,
    curves: dict[str, list[float]],
    variant: str,
) -> None:
    """Draw four relaxation curves for one CFTR variant in their original order.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Relaxation panel to populate.
    times : array_like
        Time coordinates for every model curve.
    curves : dict[str, list[float]]
        Mean curves and confidence bounds keyed by experiment and model.
    variant : str
        Variant name used in both the data keys and panel annotation.
    """
    for condition, linestyle in [("", None), ("_10uM_GLPG1837", "-.")]:
        for model, color in [("msm", "C1"), ("gme", "C0")]:
            key = f"{variant}_3mM_ATP{condition}_{model}"
            _plot_curve_band(
                ax,
                times,
                curves[f"{key}_means"],
                curves[f"{key}_lower"],
                curves[f"{key}_upper"],
                color,
                linestyle,
            )
    plot_times = np.asarray(times)
    ax.set_xlim(plot_times[0], plot_times[-1])
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.text(
        0.98,
        0.02,
        variant,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )


def _plot_kernels(
    ax: Axes, lagtimes: ArrayLike, kernels: torch.Tensor, linestyle: str
) -> None:
    """Draw every entry of a prepared memory-kernel sequence.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Kernel panel to populate.
    lagtimes : array_like
        Delay coordinates, excluding lag zero.
    kernels : torch.Tensor
        Memory kernels, including lag zero.
    linestyle : str
        Line style identifying the CFTR variant.
    """
    ax.plot(
        lagtimes,
        kernels.reshape(kernels.shape[0], -1)[1:].cpu(),
        color="C0",
        linewidth=0.5,
        linestyle=linestyle,
        label=None,
    )


def _align_irreversibility_panels(
    fig: Figure, ax_turnover: Axes, ax_msm_epr: Axes, ax_gme_epr: Axes
) -> None:
    """Equalize the rendered gaps before the two irreversibility y-axis labels.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Completed figure to draw before measuring its labels.
    ax_turnover, ax_msm_epr, ax_gme_epr : matplotlib.axes.Axes
        Consecutive ATPase, MSM, and GME axes; only the MSM axes move.
    """
    fig.draw_without_rendering()
    msm_label_bbox = artist_bbox_in_figure(fig, ax_msm_epr.yaxis.label)
    gme_label_bbox = artist_bbox_in_figure(fig, ax_gme_epr.yaxis.label)
    msm_pos = ax_msm_epr.get_position()
    msm_label_gap = msm_label_bbox.x0 - ax_turnover.get_position().x1
    gme_label_gap = gme_label_bbox.x0 - msm_pos.x1
    msm_shift = (gme_label_gap - msm_label_gap) / 2
    ax_msm_epr.set_position(
        (msm_pos.x0 + msm_shift, msm_pos.y0, msm_pos.width, msm_pos.height)
    )


def make_figure(
    solventx_curves: dict[str, list[float]],
    relax_curves: dict[str, list[float]],
    epr_df: pd.DataFrame,
    example_traces: tuple[pd.DataFrame, pd.DataFrame],
    kernels: dict[str, torch.Tensor],
    ci_multiplier: float,
) -> Figure:
    """Draw the CFTR figure using the original panel geometry and alignment.

    Parameters
    ----------
    solventx_curves : dict[str, list[float]]
        Experimental and model solvent-exchange curves and confidence bounds.
    relax_curves : dict[str, list[float]]
        Model relaxation curves and confidence bounds for each experiment.
    epr_df : pandas.DataFrame
        ATP turnover and irreversibility estimates indexed by experiment.
    example_traces : tuple[pandas.DataFrame, pandas.DataFrame]
        Wild-type and G551D example traces in their original table format.
    kernels : dict[str, torch.Tensor]
        Prepared memory kernels indexed by experiment.
    ci_multiplier : float
        Normal-distribution quantile for turnover confidence intervals.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Completed figure, ready to save.
    """
    fig, axes = _create_axes()
    ax_structure = axes.structure
    ax_trace_wt, ax_trace_mutant = axes.traces
    ax_turnover, ax_msm_epr, ax_gme_epr = axes.rates
    ax_kernel_apo, ax_kernel_glpg = axes.kernels
    ax_solvent = axes.solvent_exchange
    ax_relax_wt, ax_relax_g551d, ax_relax_l927p = axes.relaxations

    ### panel (a) ###
    ax_structure.text(
        -0.25,
        1.007,
        "High-FRET,\nNBD-dimeric",
        transform=ax_structure.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    ax_structure.text(
        0.6,
        -0.065,
        "Low-FRET,\nNBD-monomeric",
        transform=ax_structure.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
    )

    ### panel (b) ###
    nsteps_example = 1000
    plot_times = np.arange(nsteps_example + 1) * DT

    df_wt_example, df_mut_example = example_traces
    wt_FRET_example = np.array(df_wt_example["Fret_223"].iloc[: nsteps_example + 1])
    wt_ref_example = np.array(df_wt_example["Ref_223"].iloc[: nsteps_example + 1])
    del df_wt_example

    mut_FRET_example = np.array(df_mut_example["Fret_329"].iloc[: nsteps_example + 1])
    mut_ref_example = np.array(df_mut_example["Ref_329"].iloc[: nsteps_example + 1])
    del df_mut_example

    ax_trace_wt.plot(plot_times, wt_FRET_example, c="k", alpha=0.25)
    ax_trace_wt.plot(plot_times, wt_ref_example, c="k")
    ax_trace_wt.set_xlim(plot_times[0], plot_times[-1])
    ax_trace_wt.set_ylim(0.0, 0.7)
    ax_trace_wt.set_yticks(0.25 * np.arange(3))
    ax_trace_wt.text(
        0.99,
        0.03,
        "WT",
        transform=ax_trace_wt.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )

    ax_trace_mutant.plot(plot_times, mut_FRET_example, c="k", alpha=0.25)
    ax_trace_mutant.plot(plot_times, mut_ref_example, c="k")
    ax_trace_mutant.set_xlim(plot_times[0], plot_times[-1])
    ax_trace_mutant.set_ylim(0.0, 0.7)
    ax_trace_mutant.set_yticks(0.25 * np.arange(3))
    ax_trace_mutant.text(
        0.99,
        0.03,
        "Mutant (G551D)",
        transform=ax_trace_mutant.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )
    ax_trace_mutant.set_xlabel("Time (s)", fontsize=8)
    r1_trace_positions = [ax.get_position() for ax in [ax_trace_wt, ax_trace_mutant]]
    fig.text(
        min(pos.x0 for pos in r1_trace_positions) - 0.07,
        (
            min(pos.y0 for pos in r1_trace_positions)
            + max(pos.y1 for pos in r1_trace_positions)
        )
        / 2,
        "FRET",
        rotation="vertical",
        ha="center",
        va="center",
        fontsize=8,
    )

    ### panel (c) ###
    turnover_means = [
        epr_df.loc[expt]["ATP turnover mean (1 / min)"] / 60 for expt in MUT_EXPTS
    ]
    turnover_errs = [
        ci_multiplier * epr_df.loc[expt]["ATP turnover SE (1 / min)"] / 60
        for expt in MUT_EXPTS
    ]
    _plot_condition_bars(ax_turnover, turnover_means, turnover_errs, "k")
    ax_turnover.set_ylabel(r"$k_{\mathrm{ATPase}}$ (Hz)", fontsize=8)
    ax_turnover.set_ylim(0, 0.2)

    msm_epr_means = np.array(
        [1e3 * epr_df.loc[expt]["MSM_EPR_mean (kB / s)"] for expt in MUT_EXPTS]
    )
    msm_epr_lower = np.array(
        [1e3 * epr_df.loc[expt]["MSM_EPR_lower (kB / s)"] for expt in MUT_EXPTS]
    )
    msm_epr_upper = np.array(
        [1e3 * epr_df.loc[expt]["MSM_EPR_upper (kB / s)"] for expt in MUT_EXPTS]
    )
    _plot_condition_bars(
        ax_msm_epr,
        msm_epr_means,
        np.vstack([msm_epr_means - msm_epr_lower, msm_epr_upper - msm_epr_means]),
        "C1",
        error_color="C1",
    )
    ax_msm_epr.set_yticks([0.00, 0.03, 0.06, 0.09])
    ax_msm_epr.set_ylim(0.00, 0.09)
    ax_msm_epr.set_ylabel(r"$\hat{\sigma}_{\mathrm{MSM}}$ (m$k_B$/s)", fontsize=8)

    gme_epr_means = np.array(
        [1e3 * epr_df.loc[expt]["GME_EPR_mean (kB / s)"] for expt in MUT_EXPTS]
    )
    gme_epr_lower = np.array(
        [1e3 * epr_df.loc[expt]["GME_EPR_lower (kB / s)"] for expt in MUT_EXPTS]
    )
    gme_epr_upper = np.array(
        [1e3 * epr_df.loc[expt]["GME_EPR_upper (kB / s)"] for expt in MUT_EXPTS]
    )
    _plot_condition_bars(
        ax_gme_epr,
        gme_epr_means,
        np.vstack([gme_epr_means - gme_epr_lower, gme_epr_upper - gme_epr_means]),
        "C0",
        error_color="C0",
    )
    ax_gme_epr.set_yticks(40 * np.arange(4))
    ax_gme_epr.set_ylabel(
        r"$\hat{\sigma}_{\mathrm{GME}}$ (m$k_B$/s)", fontsize=8, labelpad=0
    )

    r2_positions = [ax.get_position() for ax in [ax_turnover, ax_msm_epr, ax_gme_epr]]
    r2_xcenter = (
        min(pos.x0 for pos in r2_positions) + max(pos.x1 for pos in r2_positions)
    ) / 2
    r2_ybottom = min(pos.y0 for pos in r2_positions)
    fig.legend(
        handles=[
            Patch(facecolor="white", edgecolor="k", linewidth=0.5, label="Apo"),
            Patch(
                facecolor="white",
                edgecolor="k",
                linewidth=0.5,
                hatch="////",
                label="GLPG1837",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(r2_xcenter, r2_ybottom - 0.025),
        ncols=2,
        fontsize=8,
        frameon=False,
        handlelength=1.0,
        columnspacing=1.0,
    )

    ### panel (d) ###
    plot_Ks_lagtimes = np.arange(1, N_LAGS_TOTAL) * DT

    _plot_kernels(ax_kernel_apo, plot_Ks_lagtimes, kernels["WT_3mM_ATP"], "-")
    _plot_kernels(ax_kernel_apo, plot_Ks_lagtimes, kernels["G551D_3mM_ATP"], ":")
    _plot_kernels(ax_kernel_apo, plot_Ks_lagtimes, kernels["L927P_3mM_ATP"], "--")
    ax_kernel_apo.axvline(
        x=N_LAGS_TRUNC * DT, linestyle="--", label="Cutoff", color="k", linewidth=0.5
    )
    ax_kernel_apo.set_xlim(plot_Ks_lagtimes[0], plot_Ks_lagtimes[-1])
    ax_kernel_apo.set_ylim(-1e-2, 1e-2)
    ax_kernel_apo.text(
        0.96,
        0.1,
        "Apo",
        transform=ax_kernel_apo.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )
    ax_kernel_apo.legend(
        handles=[
            Line2D([0], [0], color="k", linestyle="--", linewidth=0.5, label="Cutoff"),
            Line2D([0], [0], color="C0", linestyle="-", linewidth=0.5, label="WT"),
        ],
        loc="upper right",
        ncols=2,
        fontsize=6,
        frameon=False,
        handlelength=1.5,
        columnspacing=0.8,
    )

    _plot_kernels(
        ax_kernel_glpg, plot_Ks_lagtimes, kernels["WT_3mM_ATP_10uM_GLPG1837"], "-"
    )
    _plot_kernels(
        ax_kernel_glpg, plot_Ks_lagtimes, kernels["G551D_3mM_ATP_10uM_GLPG1837"], ":"
    )
    _plot_kernels(
        ax_kernel_glpg, plot_Ks_lagtimes, kernels["L927P_3mM_ATP_10uM_GLPG1837"], "--"
    )
    ax_kernel_glpg.axvline(
        x=N_LAGS_TRUNC * DT, linestyle="--", label="Cutoff", color="k", linewidth=0.5
    )
    ax_kernel_glpg.set_xlim(plot_Ks_lagtimes[0], plot_Ks_lagtimes[-1])
    ax_kernel_glpg.set_ylim(-1e-2, 1e-2)
    ax_kernel_glpg.text(
        0.96,
        0.1,
        r"GLPG1837",
        transform=ax_kernel_glpg.transAxes,
        ha="right",
        va="bottom",
        fontsize=6,
    )
    ax_kernel_glpg.set_xlabel(r"Delay n$\tau$ (s)", fontsize=8)
    ax_kernel_glpg.set_ylabel(r"$\hat{K}_{ij}^{(n)}$", fontsize=8, labelpad=0)
    ax_kernel_glpg.yaxis.set_label_coords(-0.2, 0.975)
    ax_kernel_glpg.set_xticks(0.1 + 0.6 * np.arange(7))
    ax_kernel_glpg.legend(
        handles=[
            Line2D([0], [0], color="C0", linestyle=":", linewidth=0.5, label="G551D"),
            Line2D([0], [0], color="C0", linestyle="--", linewidth=0.5, label="L927P"),
        ],
        loc="upper right",
        ncols=2,
        fontsize=6,
        frameon=False,
        handlelength=1.5,
        columnspacing=0.8,
    )

    ### panel (e) ###
    for model, time_key, color in [
        ("expt", "expt_times", "k"),
        ("msm", "model_times", "C1"),
        ("gme", "model_times", "C0"),
    ]:
        _plot_curve_band(
            ax_solvent,
            solventx_curves[time_key],
            solventx_curves[f"{model}_means"],
            solventx_curves[f"{model}_lower"],
            solventx_curves[f"{model}_upper"],
            color,
        )
    ax_solvent.set_xlim(0.0, solventx_curves["expt_times"][-1])
    ax_solvent.set_ylim(0.56, 0.84)
    ax_solvent.set_xlabel("Time from solvent exchange (s)", fontsize=8)
    ax_solvent.set_ylabel("Dimer fraction", fontsize=8, labelpad=0)
    ax_solvent.yaxis.set_label_coords(-0.17, 0.42)
    ax_solvent.legend(
        handles=[
            (
                Patch(facecolor="k", edgecolor="none", alpha=0.25),
                Line2D([0], [0], color="k", linestyle="-", linewidth=0.5),
            ),
            (
                Patch(facecolor="C1", edgecolor="none", alpha=0.25),
                Line2D([0], [0], color="C1", linestyle="-", linewidth=0.5),
            ),
            (
                Patch(facecolor="C0", edgecolor="none", alpha=0.25),
                Line2D([0], [0], color="C0", linestyle="-", linewidth=0.5),
            ),
        ],
        labels=["Experiment (0.95 CI)", "MSM (0.95 CI)", "GME (0.95 CI)"],
        loc="upper left",
        fontsize=6,
        frameon=False,
        handlelength=1.0,
        handler_map={tuple: HandlerTuple(ndivide=1)},
    )

    ### panel (f) ###
    relax_times = np.arange(NSTEPS_RELAX + 1) * DT

    # WT models
    _plot_relaxation_panel(ax_relax_wt, relax_times, relax_curves, "WT")
    ax_relax_wt.set_ylim(0.0, 1.0)
    ax_relax_wt.yaxis.set_label_coords(-0.275, 0.0)
    ax_relax_wt.set_ylabel("Dimer fraction", fontsize=8, labelpad=0)

    # G551D models
    _plot_relaxation_panel(ax_relax_g551d, relax_times, relax_curves, "G551D")
    ax_relax_g551d.legend(
        handles=[
            (
                Patch(facecolor="C1", edgecolor="none", alpha=0.25),
                Line2D([0], [0], color="C1", linestyle="-", linewidth=0.5),
            ),
            (
                Patch(facecolor="C0", edgecolor="none", alpha=0.25),
                Line2D([0], [0], color="C0", linestyle="-", linewidth=0.5),
            ),
            (
                Patch(facecolor="C1", edgecolor="none", alpha=0.25),
                Line2D([0], [0], color="C1", linestyle="-.", linewidth=0.5),
            ),
            (
                Patch(facecolor="C0", edgecolor="none", alpha=0.25),
                Line2D([0], [0], color="C0", linestyle="-.", linewidth=0.5),
            ),
        ],
        labels=[
            "Apo MSM (0.95 CI)",
            "Apo GME (0.95 CI)",
            "GLPG1837 MSM (0.95 CI)",
            "GLPG1837 GME (0.95 CI)",
        ],
        loc="upper center",
        fontsize=6,
        frameon=False,
        handlelength=1.0,
        handler_map={tuple: HandlerTuple(ndivide=1)},
    )

    # L927P models
    _plot_relaxation_panel(ax_relax_l927p, relax_times, relax_curves, "L927P")

    ### annotations ###
    ax_structure.text(
        -0.42,
        1.01,
        "(a)",
        transform=ax_structure.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    ax_trace_wt.text(
        -0.17,
        1.07,
        "(b)",
        transform=ax_trace_wt.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    ax_turnover.text(
        -0.77,
        1.07,
        "(c)",
        transform=ax_turnover.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    ax_kernel_apo.text(
        -0.28,
        1.08,
        "(d)",
        transform=ax_kernel_apo.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    ax_solvent.text(
        -0.24,
        1.04,
        "(e)",
        transform=ax_solvent.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    ax_relax_wt.text(
        -0.39,
        1.1,
        "(f)",
        transform=ax_relax_wt.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )

    _align_irreversibility_panels(fig, ax_turnover, ax_msm_epr, ax_gme_epr)
    return fig


def main() -> None:
    """Analyze the CFTR models and save the manuscript figure."""
    ### SETUP ###
    norm_CI_ppf_one_sided = -norm.ppf(0.5 - CI_PCT / 2.0).item()
    apply_plot_style()
    plt.rcParams.update({"hatch.linewidth": 0.5})

    ### SOLVENT-EXCHANGE CURVES ###
    if SOLVENTX_CURVES_FN in os.listdir(RES_DIR):
        with open(RES_DIR / SOLVENTX_CURVES_FN, "r") as f:
            solventx_curves = json.load(f)
    else:
        L.seed_everything(SEED)
        solventx_curves = {}

        # load experimental solvent-exchange curves
        df = pd.read_excel(SOLVENTX_EXPT_FN)
        dt_inject = df["Time (s)"].iloc[1] - df["Time (s)"].iloc[0]
        start_timestep = ceil(MIXING_TIME / dt_inject)
        expt_solventx_mean = (
            df["Mean high FRET occupancy (%)"].iloc[start_timestep:] / 100
        )
        expt_solventx_err = (
            df["SD (%)"].iloc[start_timestep:]
            / 100
            / np.sqrt(NPATCHES_SOLVENTX)
            * norm_CI_ppf_one_sided
        )

        # save processed experimental solvent-exchange curves
        solventx_curves["expt_means"] = expt_solventx_mean.to_list()
        solventx_curves["expt_lower"] = (
            expt_solventx_mean - expt_solventx_err
        ).to_list()
        solventx_curves["expt_upper"] = (
            expt_solventx_mean + expt_solventx_err
        ).to_list()
        solventx_curves["expt_times"] = (
            df["Time (s)"].iloc[start_timestep:] - df["Time (s)"].iloc[start_timestep]
        ).to_list()

        # create function to sample initial high-FRET fractions
        solventx_start_mean = float(expt_solventx_mean.iloc[0])
        solventx_start_err = float(expt_solventx_err.iloc[0])
        _get_start_frac_high_FRET = lambda: float(
            norm.rvs(loc=solventx_start_mean, scale=solventx_start_err)
        )
        nsteps_solventx_models = ceil(
            (df["Time (s)"].max() - df["Time (s)"].iloc[start_timestep]) / DT
        )
        del df, expt_solventx_mean, expt_solventx_err

        # initialize solvent-exchange model curves
        bootstrap_WT_apo_dir = RES_DIR / WT_APO_DIR / BOOTSTRAP_DIR
        bootstrap_WT_apo_Us_fns = matching_paths(bootstrap_WT_apo_dir, BOOTSTRAP_US_FN)
        print(f"{len(bootstrap_WT_apo_Us_fns)} bootstraps detected")
        msm_bootstrap_solventx_buffer = np.empty(
            (len(bootstrap_WT_apo_Us_fns), nsteps_solventx_models + 1)
        )
        gme_bootstrap_solventx_buffer = msm_bootstrap_solventx_buffer.copy()

        # iterate over solvent-exchange bootstrap models
        for i in range(len(bootstrap_WT_apo_Us_fns)):
            p_high_0 = _get_start_frac_high_FRET()
            initial_dist = torch.tensor([1.0 - p_high_0, p_high_0], dtype=torch.float64)
            Us = torch.load(
                bootstrap_WT_apo_dir / bootstrap_WT_apo_Us_fns[i], weights_only=True
            )

            msm = TransferMatrixNZGME(Us[:2])
            _, integrals_msm = msm.integrate(
                nsteps_solventx_models, initial_dist=initial_dist
            )
            msm_bootstrap_solventx_buffer[i] = integrals_msm[:, 1].cpu().numpy()

            gme = TransferMatrixNZGME(Us[: N_LAGS_TRUNC + 2])
            _, integrals_gme = gme.integrate(
                nsteps_solventx_models, initial_dist=initial_dist
            )
            gme_bootstrap_solventx_buffer[i] = integrals_gme[:, 1].cpu().numpy()

        solventx_msm_lower, solventx_msm_upper = get_bootstrap_curve_CI(
            msm_bootstrap_solventx_buffer, CI_PCT
        )
        solventx_gme_lower, solventx_gme_upper = get_bootstrap_curve_CI(
            gme_bootstrap_solventx_buffer, CI_PCT
        )

        solventx_curves["msm_lower"] = solventx_msm_lower.tolist()
        solventx_curves["msm_upper"] = solventx_msm_upper.tolist()
        solventx_curves["gme_lower"] = solventx_gme_lower.tolist()
        solventx_curves["gme_upper"] = solventx_gme_upper.tolist()
        solventx_curves["model_times"] = (
            np.arange(nsteps_solventx_models + 1) * DT
        ).tolist()
        del (
            bootstrap_WT_apo_Us_fns,
            msm_bootstrap_solventx_buffer,
            gme_bootstrap_solventx_buffer,
            solventx_msm_lower,
            solventx_msm_upper,
            solventx_gme_lower,
            solventx_gme_upper,
        )

        # get mean solvent-exchange model curves
        Us = torch.load(RES_DIR / WT_APO_DIR / MAIN_RES_US_FN, weights_only=True)
        initial_dist = torch.tensor(
            [1.0 - solventx_start_mean, solventx_start_mean], dtype=torch.float64
        )

        msm = TransferMatrixNZGME(Us[:2])
        _, integrals_msm = msm.integrate(
            nsteps_solventx_models, initial_dist=initial_dist
        )
        solventx_curves["msm_means"] = integrals_msm[:, 1].cpu().numpy().tolist()

        gme = TransferMatrixNZGME(Us[: N_LAGS_TRUNC + 2])
        _, integrals_gme = gme.integrate(
            nsteps_solventx_models, initial_dist=initial_dist
        )
        solventx_curves["gme_means"] = integrals_gme[:, 1].cpu().numpy().tolist()

        del Us, msm, gme, integrals_msm, integrals_gme

        # save solvent-exchange curves
        with open(RES_DIR / SOLVENTX_CURVES_FN, "w") as f:
            json.dump(solventx_curves, f)

    #### INFERRED RELAXATION CURVES ###
    if RELAXATION_FN in os.listdir(RES_DIR):
        with open(RES_DIR / RELAXATION_FN, "r") as f:
            relax_curves = json.load(f)
    else:
        relax_curves = {}

        for expt in EXPTS:  # iterate over experiments
            bootstrap_dir = RES_DIR / expt / BOOTSTRAP_DIR
            bootstrap_Us_fns = matching_paths(bootstrap_dir, BOOTSTRAP_US_FN)
            print(
                f"{expt.replace('_', ' ')} CFTR: {len(bootstrap_Us_fns)} bootstraps detected."
            )

            msm_bootstrap_relax_buffer = np.empty(
                (len(bootstrap_Us_fns), NSTEPS_RELAX + 1)
            )
            gme_bootstrap_relax_buffer = msm_bootstrap_relax_buffer.copy()
            initial_dist = torch.tensor(
                [1.0, 0.0, 0.0] if expt in MUT_EXPTS else [1.0, 0.0],
                dtype=torch.float64,
            )

            for i in tqdm(range(len(bootstrap_Us_fns)), desc="Bootstraps"):
                Us = torch.load(bootstrap_dir / bootstrap_Us_fns[i], weights_only=True)

                msm = TransferMatrixNZGME(Us[:2])
                _, integrals_msm = msm.integrate(
                    NSTEPS_RELAX, initial_dist=initial_dist, verbose=False
                )
                msm_bootstrap_relax_buffer[i] = integrals_msm[:, -1].cpu().numpy()

                gme = TransferMatrixNZGME(Us[: N_LAGS_TRUNC + 2])
                _, integrals_gme = gme.integrate(
                    NSTEPS_RELAX, initial_dist=initial_dist, verbose=False
                )
                gme_bootstrap_relax_buffer[i] = integrals_gme[:, -1].cpu().numpy()

            relax_msm_lower, relax_msm_upper = get_bootstrap_curve_CI(
                msm_bootstrap_relax_buffer, CI_PCT
            )
            relax_gme_lower, relax_gme_upper = get_bootstrap_curve_CI(
                gme_bootstrap_relax_buffer, CI_PCT
            )

            relax_curves[expt + "_msm_lower"] = relax_msm_lower.tolist()
            relax_curves[expt + "_msm_upper"] = relax_msm_upper.tolist()
            relax_curves[expt + "_gme_lower"] = relax_gme_lower.tolist()
            relax_curves[expt + "_gme_upper"] = relax_gme_upper.tolist()
            del (
                bootstrap_Us_fns,
                msm_bootstrap_relax_buffer,
                gme_bootstrap_relax_buffer,
                relax_msm_lower,
                relax_msm_upper,
                relax_gme_lower,
                relax_gme_upper,
            )

            Us = torch.load(RES_DIR / expt / MAIN_RES_US_FN, weights_only=True)

            msm = TransferMatrixNZGME(Us[:2])
            _, integrals_msm = msm.integrate(
                NSTEPS_RELAX, initial_dist=initial_dist, verbose=False
            )
            relax_curves[expt + "_msm_means"] = (
                integrals_msm[:, -1].cpu().numpy().tolist()
            )

            gme = TransferMatrixNZGME(Us[: N_LAGS_TRUNC + 2])
            _, integrals_gme = gme.integrate(
                NSTEPS_RELAX, initial_dist=initial_dist, verbose=False
            )
            relax_curves[expt + "_gme_means"] = (
                integrals_gme[:, -1].cpu().numpy().tolist()
            )

            del Us, msm, gme, integrals_msm, integrals_gme

        with open(RES_DIR / RELAXATION_FN, "w") as f:
            json.dump(relax_curves, f)

    ### IRREVERSIBILITIES ###
    if IRREVERSIBILITY_FN in os.listdir(RES_DIR):
        # Ethiopian People's Revolutionary Democratic Front? D:
        epr_df = pd.read_csv(RES_DIR / IRREVERSIBILITY_FN, index_col=0)
    else:
        epr_df = pd.read_csv(RES_DIR / ATPASE_RATES_FN, index_col=0)
        new_cols = [
            "MSM_EPR_mean (kB / s)",
            "MSM_EPR_lower (kB / s)",
            "MSM_EPR_upper (kB / s)",
            "GME_EPR_mean (kB / s)",
            "GME_EPR_lower (kB / s)",
            "GME_EPR_upper (kB / s)",
        ]
        epr_df[new_cols] = np.nan
        epr_df[new_cols] = epr_df[new_cols].astype(float)

        for expt in EXPTS:
            bootstrap_dir = RES_DIR / expt / BOOTSTRAP_DIR
            bootstrap_Gs_fns = matching_paths(bootstrap_dir, BOOTSTRAP_GS_FN)
            bootstrap_Us_fns = matching_paths(bootstrap_dir, BOOTSTRAP_US_FN)
            assert len(bootstrap_Us_fns) == len(bootstrap_Gs_fns), (
                "unequal NZ and TCL bootstraps"
            )
            print(
                f"{expt.replace('_', ' ')} CFTR: {len(bootstrap_Gs_fns)} bootstraps detected."
            )
            epr_buffer = np.empty((len(bootstrap_Gs_fns), 2), dtype=np.float64)

            for i in tqdm(range(len(bootstrap_Gs_fns)), desc="Bootstraps", leave=False):
                U = torch.load(bootstrap_dir / bootstrap_Us_fns[i], weights_only=True)[
                    N_LAGS_TRUNC
                ]
                msm = MarkovChain(U, DT * N_LAGS_TRUNC, device="cpu")
                epr_buffer[i, 0] = msm.get_2nd_local_epr().item()

                Gs = torch.load(bootstrap_dir / bootstrap_Gs_fns[i], weights_only=True)
                assert Gs.shape[0] >= 3, "Gs should have lags 0, 1, and 2."
                gme = MarkovChain(Gs, DT * round(N_LAGS_TRUNC / 2), device="cpu")
                epr_buffer[i, 1] = gme.get_3rd_local_epr().item()

            epr_lower, epr_upper = get_bootstrap_curve_CI(epr_buffer, CI_PCT)
            epr_df.at[expt, "MSM_EPR_lower (kB / s)"] = float(epr_lower[0])
            epr_df.at[expt, "MSM_EPR_upper (kB / s)"] = float(epr_upper[0])
            epr_df.at[expt, "GME_EPR_lower (kB / s)"] = float(epr_lower[1])
            epr_df.at[expt, "GME_EPR_upper (kB / s)"] = float(epr_upper[1])
            del epr_lower, epr_upper, epr_buffer

            U = torch.load(RES_DIR / expt / MAIN_RES_US_FN, weights_only=True)[
                N_LAGS_TRUNC
            ]
            msm = MarkovChain(U, DT * N_LAGS_TRUNC, device="cpu")
            epr_df.at[expt, "MSM_EPR_mean (kB / s)"] = float(
                msm.get_2nd_local_epr().item()
            )

            Gs = torch.load(RES_DIR / expt / MAIN_RES_GS_FN, weights_only=True)
            assert Gs.shape[0] >= 3, "Gs should have lags 0, 1, and 2."
            gme = MarkovChain(Gs, DT * round(N_LAGS_TRUNC / 2), device="cpu")
            epr_df.at[expt, "GME_EPR_mean (kB / s)"] = float(
                gme.get_3rd_local_epr().item()
            )

        epr_df.to_csv(RES_DIR / IRREVERSIBILITY_FN)

    # Load the remaining figure inputs before drawing.
    example_traces = (
        pd.read_csv(DATA_DIR / "WT_3mM_ATP/expt_1.csv", index_col=False),
        pd.read_csv(DATA_DIR / "G551D_3mM_ATP/expt_4.csv", index_col=False),
    )
    kernels = {}
    for expt in [
        "WT_3mM_ATP",
        "G551D_3mM_ATP",
        "L927P_3mM_ATP",
        "WT_3mM_ATP_10uM_GLPG1837",
        "G551D_3mM_ATP_10uM_GLPG1837",
        "L927P_3mM_ATP_10uM_GLPG1837",
    ]:
        Us = torch.load(RES_DIR / expt / MAIN_RES_US_FN, weights_only=True)
        kernels[expt] = get_Ks_from_Us(Us, verbose=False)
    fig = make_figure(
        solventx_curves,
        relax_curves,
        epr_df,
        example_traces,
        kernels,
        norm_CI_ppf_one_sided,
    )
    fig.savefig(RES_DIR / FIG_FN, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
