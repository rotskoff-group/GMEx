"""scripts/postprocess/BMF1.py

Analyze TCL-GME-DT models of bovine mitochondrial F1 ATPase trajectories from
R. Kobayashi, H. Ueno, C.B. Li, and H. Noji,
Rotary catalysis of bovine mitochondrial F1-ATPase studied by single-molecule experiments,
Proc. Natl. Acad. Sci. U.S.A. 117, 1447 (2021).
The trajectory is coarse-grained by crude assignment to histogram peaks.
This script takes about 30 s to run.
"""

### IMPORTS ###
import json
from dataclasses import dataclass

import lightning as L
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from scipy.stats import norm
from utils import (
    apply_plot_style,
    artist_bbox_in_figure,
    bbox_center,
    matching_paths,
    style_axes,
)

from gmex.markov_process import MarkovChain
from gmex.utils import (
    get_bootstrap_curve_CI,
    get_data_dir,
    get_results_dir,
    load_times_macrostates,
)

### CONFIGURATIONS ###
### shared ###
DATA_DIR = get_data_dir() / "BMF1"
RES_DIR = get_results_dir() / "BMF1"
SEED = 42
CI_PCT = 0.95
DWELL_FN = "BMF1-dwell.json"
FIG_FN = "BMF1-fig-no-ribbon.pdf"
DELTA = 290  # for some reason all the angles are shifted 290 degs relative to the paper

### 1uM ATPgS model ###
DATA_DIR_ATPgS = DATA_DIR / "ATPgS_1uM"
RAW_FN_ATPgS = DATA_DIR_ATPgS / "raw.txt"
RES_DIR_ATPgS = RES_DIR / "ATPgS_1uM"
MAIN_RES_GS_FN_ATPgS = RES_DIR_ATPgS / "BMF1-ATPgS-1uM-M6-L16-TCL-Gs.pt"
BOOTSTRAP_DIR_ATPgS = RES_DIR_ATPgS / "bootstraps"
BOOTSTRAP_GS_FN_ATPgS = "BMF1-ATPgS-1uM-M6-L2-TCL-Gs-BS*.pt"
N_LAGS_TRUNC_ATPgS = 2

### 3mM ATP model ###
DATA_DIR_ATP = DATA_DIR / "ATP_3mM"
RAW_FN_ATP = DATA_DIR_ATP / "raw.txt"
RES_DIR_ATP = RES_DIR / "ATP_3mM"
MAIN_RES_GS_FN_ATP = RES_DIR_ATP / "BMF1-ATP-3mM-M6-L16-TCL-Gs.pt"
BOOTSTRAP_DIR_ATP = RES_DIR_ATP / "bootstraps"
BOOTSTRAP_GS_FN_ATP = "BMF1-ATP-3mM-M6-L5-TCL-Gs-BS*.pt"
N_LAGS_TRUNC_ATP = 5


### HELPERS ###
def _get_even_odd_mean_dwells(
    Gs: torch.Tensor, dt: float, cutoff: int, max_timestep: int = 1000
) -> tuple[float, float, float, float]:
    """Get even- and odd-peak mean dwell times."""
    gme = MarkovChain(Gs[: cutoff + 1], dt, device=device)
    msm = MarkovChain(Gs[1], dt, device=device)
    gme_dwell_probs = gme.dwell_probabilities().to(device)
    msm_dwell_probs = msm.dwell_probabilities().to(device)
    gme_dwell_means = (gme_dwell_probs * torch.arange(max_timestep, device=device)).sum(
        dim=1
    ) * dt
    msm_dwell_means = (msm_dwell_probs * torch.arange(max_timestep, device=device)).sum(
        dim=1
    ) * dt
    return (
        gme_dwell_means[::2].mean().cpu().item(),
        msm_dwell_means[::2].mean().cpu().item(),
        gme_dwell_means[1::2].mean().cpu().item(),
        msm_dwell_means[1::2].mean().cpu().item(),
    )


@dataclass
class _FigureAxes:
    """Axes for structural, trajectory, propagator, and dwell-time panels.

    Attributes
    ----------
    structure : matplotlib.axes.Axes
        Structural illustration and labels.
    ATPgS_trace, ATP_trace : matplotlib.axes.Axes
        Example accumulated-angle trajectories.
    ATPgS_histogram, ATP_histogram : matplotlib.axes.Axes
        Angle histograms for even and odd macrostates.
    ATPgS_propagator, ATP_propagator : matplotlib.axes.Axes
        Time-local propagator estimates.
    ATPgS_dwell, ATP_dwell : matplotlib.axes.Axes
        Mean dwell-time comparisons.
    """

    structure: Axes
    ATPgS_trace: Axes
    ATPgS_histogram: Axes
    ATP_trace: Axes
    ATP_histogram: Axes
    ATPgS_propagator: Axes
    ATP_propagator: Axes
    ATPgS_dwell: Axes
    ATP_dwell: Axes


def _create_axes(fig: Figure) -> _FigureAxes:
    """Create and size nine BMF1 figure axes.

    Parameter
    ---------
    fig : matplotlib.figure.Figure
        Figure to populate with axes.

    Returns
    -------
    _FigureAxes
        Named axes in figure layout.
    """
    outer = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[1, 2.2])
    top = outer[0].subgridspec(
        1, 5, width_ratios=[2.0, 0.85, 0.65, 0.85, 0.65], wspace=0.0
    )
    structure = fig.add_subplot(top[0, 0])
    ATPgS_trace = fig.add_subplot(top[0, 1])
    ATPgS_histogram = fig.add_subplot(top[0, 2], sharey=ATPgS_trace)
    ATP_trace = fig.add_subplot(top[0, 3], sharey=ATPgS_trace)
    ATP_histogram = fig.add_subplot(top[0, 4], sharey=ATPgS_trace)

    bottom = outer[1].subgridspec(1, 2, width_ratios=[1, 2], wspace=0.32)
    propagators = bottom[0, 0].subgridspec(2, 1, hspace=0.22)
    dwells = bottom[0, 1].subgridspec(1, 2, wspace=0.48)
    ATPgS_propagator = fig.add_subplot(propagators[0, 0])
    ATP_propagator = fig.add_subplot(propagators[1, 0])
    ATPgS_dwell = fig.add_subplot(dwells[0, 0])
    ATP_dwell = fig.add_subplot(dwells[0, 1])

    style_axes(fig.axes)
    fig.subplots_adjust(left=0.09, top=0.9, hspace=0.5)
    propagator_left_extension = 0.015
    for ax in (ATPgS_propagator, ATP_propagator):
        bounds = ax.get_position()
        ax.set_position(
            (
                bounds.x0 - propagator_left_extension,
                bounds.y0,
                bounds.width + propagator_left_extension,
                bounds.height,
            )
        )
    structure.axis("off")
    return _FigureAxes(
        structure,
        ATPgS_trace,
        ATPgS_histogram,
        ATP_trace,
        ATP_histogram,
        ATPgS_propagator,
        ATP_propagator,
        ATPgS_dwell,
        ATP_dwell,
    )


def _plot_trace_and_histogram(
    trace_ax: Axes,
    histogram_ax: Axes,
    data: pd.DataFrame,
    dt: float,
    start_frame: int,
    end_frame: int,
    condition: str,
    odd_color: str,
) -> None:
    """Draw condition's angle trace and state-resolved histogram.

    Parameters
    ----------
    trace_ax, histogram_ax : matplotlib.axes.Axes
        Axes for example trajectory and full angle histogram.
    data : pandas.DataFrame
        Prepared angles, accumulated angles, and macrostate assignments.
    dt : float
        Time between recorded frames in milliseconds.
    start_frame, end_frame : int
        Inclusive frame interval for example trajectory.
    condition : str
        Condition label drawn inside trace panel.
    odd_color : str
        Histogram color for odd-numbered macrostates.
    """
    n_frames = end_frame - start_frame + 1
    angle_offset = data["Angle"][start_frame] - data["Accum"][start_frame]
    trace_ax.plot(
        dt * np.arange(n_frames),
        data["Accum"][start_frame - 1 : end_frame] + angle_offset,
        "k",
    )
    trace_ax.set_xlabel("Time (ms)", fontsize=8)
    trace_ax.text(
        0.9,
        0.05,
        condition,
        transform=trace_ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
    )
    bin_edges = [i * 2.5 for i in range(145)]
    for parity, color in ((0, "C6"), (1, odd_color)):
        histogram_ax.hist(
            data.loc[data["State"] % 2 == parity, "Angle"],
            bins=bin_edges,
            orientation="horizontal",
            color=color,
        )
    histogram_ax.set_xlabel(r"Frames $N$", fontsize=8)


def _plot_propagators(
    ax: Axes,
    Gs: torch.Tensor,
    dt: float,
    cutoff: int,
    condition: str,
    cutoff_label: str | None = None,
) -> Line2D:
    """Draw time-local propagator entries and cutoffs.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Panel for propagator curves.
    Gs : torch.Tensor
        Estimated time-local propagators including at lag zero.
    dt : float
        Time between recorded frames in ms.
    cutoff : int
        Truncation lag in recorded frames.
    condition : str
        Condition label drawn inside panel.
    cutoff_label : str or None, optional
        Legend label for cutoff line.

    Returns
    -------
    matplotlib.lines.Line2D
        Cutoff line for shared figure legend.
    """
    lags = np.arange(1, Gs.shape[0]) * dt
    ax.plot(lags, Gs.reshape(Gs.shape[0], -1)[1:].cpu(), linewidth=0.5, color="C0")
    ax.set_xlim(lags[0], lags[-1])
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(6) * 0.2)
    ax.set_ylabel(r"$\hat{G}^{(n)}_{ij}$", fontsize=8)
    cutoff_line = ax.axvline(
        x=cutoff * dt,
        linestyle="--",
        label=cutoff_label,
        color="k",
        linewidth=0.5,
    )
    ax.text(
        0.95,
        0.5,
        condition,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=8,
    )
    return cutoff_line


def _add_annotations(fig: Figure, axes: _FigureAxes, cutoff_line: Line2D) -> None:
    """Place shared labels, legends, and panel letters from final axes bounds.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure with all panel contents drawn.
    axes : _FigureAxes
        Named axes with dwell panels having box aspects already set.
    cutoff_line : matplotlib.lines.Line2D
        Propagator cutoff line to include in shared legend.
    """
    trace_axes = (
        axes.ATPgS_trace,
        axes.ATPgS_histogram,
        axes.ATP_trace,
        axes.ATP_histogram,
    )
    trace_bounds = Bbox.union([ax.get_position() for ax in trace_axes])
    structure_bounds = axes.structure.get_position()
    trace_legend_y = trace_bounds.y1 + 0.025
    panel_a_x = structure_bounds.x0 - 0.3 * structure_bounds.width
    rotor_y = (trace_legend_y - structure_bounds.y0) / structure_bounds.height
    for ax in trace_axes:
        ax.xaxis.set_label_coords(0.5, -0.2)
    propagator_bounds = axes.ATPgS_propagator.get_position()
    propagator_ylabel_x = (panel_a_x - propagator_bounds.x0) / propagator_bounds.width
    for ax in (axes.ATPgS_propagator, axes.ATP_propagator):
        ax.yaxis.set_label_coords(propagator_ylabel_x, 0.5)
        ax.yaxis.label.set_verticalalignment("top")

    axes.structure.text(
        0.5,
        rotor_y,
        r"Subunit $\gamma$",
        transform=axes.structure.transAxes,
        color="#B8860B",
        ha="right",
        va="center",
        fontsize=8,
    )
    fig.legend(
        handles=[
            Patch(facecolor="C6", edgecolor="none", label="Catalytic"),
            Patch(facecolor="C5", edgecolor="none", label="Binding"),
            Patch(facecolor="darkolivegreen", edgecolor="none", label="Short"),
        ],
        loc="center",
        bbox_to_anchor=(bbox_center(trace_bounds)[0], trace_legend_y),
        ncol=3,
        fontsize=8,
        frameon=False,
        handlelength=0.75,
        columnspacing=1.0,
    )

    # get_position applies dwell panel's box aspect before measurement
    dwell_bounds = Bbox.union(
        [axes.ATPgS_dwell.get_position(), axes.ATP_dwell.get_position()]
    )
    propagator_bounds = Bbox.union(
        [axes.ATPgS_propagator.get_position(), axes.ATP_propagator.get_position()]
    )
    lower_legend_top_y = dwell_bounds.y1 + 0.08
    fig.legend(
        handles=[cutoff_line],
        labels=["Cutoff"],
        loc="upper center",
        bbox_to_anchor=(bbox_center(propagator_bounds)[0], lower_legend_top_y - 0.017),
        fontsize=8,
        frameon=False,
        handlelength=1.5,
    )
    dwell_handles, dwell_labels = axes.ATPgS_dwell.get_legend_handles_labels()
    dwell_legend_items = dict(zip(dwell_labels, dwell_handles))
    dwell_labels = [
        "Infeasible region",
        "MSM (0.95 CI)",
        "CPD (0.95 CI)",
        "GME (0.95 CI)",
    ]
    dwell_legend = fig.legend(
        handles=[dwell_legend_items[label] for label in dwell_labels],
        labels=dwell_labels,
        loc="upper center",
        bbox_to_anchor=(bbox_center(dwell_bounds)[0], lower_legend_top_y),
        ncol=2,
        fontsize=8,
        frameon=False,
        handlelength=1.0,
        columnspacing=1.0,
    )
    axes.structure.text(
        -0.3,
        rotor_y,
        "(a)",
        transform=axes.structure.transAxes,
        ha="left",
        va="center",
        fontsize=8,
    )

    # draw once to measure angle label and first row of legend text
    fig.draw_without_rendering()
    panel_b_x = artist_bbox_in_figure(fig, axes.ATPgS_trace.yaxis.label).x0 - 0.005
    dwell_legend_first_row_y = max(
        bbox_center(artist_bbox_in_figure(fig, text))[1]
        for text in dwell_legend.get_texts()
    )
    for label, x, y in (
        ("(b)", panel_b_x, trace_legend_y),
        ("(c)", panel_a_x, dwell_legend_first_row_y),
        ("(d)", panel_b_x, dwell_legend_first_row_y),
    ):
        fig.text(x, y, label, ha="left", va="center", fontsize=8)


def make_figure(
    df_ATPgS: pd.DataFrame,
    df_ATP: pd.DataFrame,
    dt_ATPgS: float,
    dt_ATP: float,
    Gs_ATPgS: torch.Tensor,
    Gs_ATP: torch.Tensor,
    dwells: dict[str, float],
) -> Figure:
    """Draw BMF1 figure from prepared trajectories and model summaries.

    Parameters
    ----------
    df_ATPgS, df_ATP : pandas.DataFrame
        Prepared trajectory data for two experimental conditions.
    dt_ATPgS, dt_ATP : float
        Time between recorded frames for each condition in ms.
    Gs_ATPgS, Gs_ATP : torch.Tensor
        Estimated time-local propagators including at lag zero.
    dwells : dict[str, float]
        Mean dwell estimates and confidence-interval error widths.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with desired panel layout and annotations.
    """
    fig = plt.figure(figsize=(6, 6.5))
    axes = _create_axes(fig)

    ATPgS_start_frame, ATPgS_end_frame = 3354, 3474  # representative...
    _plot_trace_and_histogram(
        axes.ATPgS_trace,
        axes.ATPgS_histogram,
        df_ATPgS,
        dt_ATPgS,
        start_frame=ATPgS_start_frame,
        end_frame=ATPgS_end_frame,
        condition=r"ATP$\gamma$S",
        odd_color="C5",
    )
    axes.ATPgS_trace.set_xlim(0, ATPgS_end_frame - ATPgS_start_frame)
    axes.ATPgS_trace.set_xticks(np.arange(5) * 30)
    axes.ATPgS_trace.set_ylabel(r"Imaged angle (rad)", fontsize=8)
    axes.ATPgS_histogram.set_xlim(0, 175)
    axes.ATPgS_histogram.set_xticks([50, 100])

    _plot_trace_and_histogram(
        axes.ATP_trace,
        axes.ATP_histogram,
        df_ATP,
        dt_ATP,
        start_frame=493,  # also representative!
        end_frame=551,
        condition="ATP",
        odd_color="darkolivegreen",
    )
    axes.ATP_trace.set_xlim(0, 1.2)
    axes.ATP_trace.set_xticks(np.arange(5) * 0.3)
    axes.ATP_histogram.set_xlim(0, 750)
    axes.ATP_histogram.set_xticks([300, 600])
    for ax in (axes.ATPgS_histogram, axes.ATP_trace, axes.ATP_histogram):
        ax.tick_params(labelleft=False)
    for ax in (
        axes.ATPgS_trace,
        axes.ATPgS_histogram,
        axes.ATP_trace,
        axes.ATP_histogram,
    ):
        ax.set_ylim(0, 360)
        ax.set_yticks(np.arange(4) * 120)
        ax.set_yticklabels(["0", r"$\frac{2\pi}{3}$", r"$\frac{4\pi}{3}$", r"$2\pi$"])

    cutoff_line = _plot_propagators(
        axes.ATPgS_propagator,
        Gs_ATPgS,
        dt_ATPgS,
        N_LAGS_TRUNC_ATPgS,
        condition=r"ATP$\gamma$S",
        cutoff_label="Cutoff",
    )
    axes.ATPgS_propagator.set_xticks(np.arange(6) * 3 + 1)
    _plot_propagators(
        axes.ATP_propagator, Gs_ATP, dt_ATP, N_LAGS_TRUNC_ATP, condition="ATP"
    )
    axes.ATP_propagator.set_xticks(np.arange(0, 4) * 0.1 + 0.05)
    axes.ATP_propagator.set_xlabel(r"Lagtime $n\tau$ (ms)", fontsize=8)

    ### panel (d) ###
    max_feasible_dwell_ATPgS = (
        np.ptp(df_ATPgS["Time"]) / np.ptp(df_ATPgS["Revo"]) / 3.0
    )  # cuz three sets of dwells per full rotation
    axes.ATPgS_dwell.errorbar(
        [dwells["ATPgS_cat_cpd"]],
        [dwells["ATPgS_bind_cpd"]],
        xerr=[dwells["ATPgS_cat_cpd_error"]],
        yerr=[dwells["ATPgS_bind_cpd_error"]],
        marker="o",
        markerfacecolor="none",
        capsize=3,
        color="C2",
        elinewidth=1.0,
        label="CPD (0.95 CI)",
    )
    axes.ATPgS_dwell.errorbar(
        [dwells["ATPgS_cat_msm"]],
        [dwells["ATPgS_bind_msm"]],
        xerr=[[dwells["ATPgS_cat_msm_lower"]], [dwells["ATPgS_cat_msm_upper"]]],
        yerr=[[dwells["ATPgS_bind_msm_lower"]], [dwells["ATPgS_bind_msm_upper"]]],
        marker="o",
        markerfacecolor="none",
        capsize=3,
        color="C1",
        elinewidth=1.0,
        label="MSM (0.95 CI)",
    )
    axes.ATPgS_dwell.errorbar(
        [dwells["ATPgS_cat_gme"]],
        [dwells["ATPgS_bind_gme"]],
        xerr=[[dwells["ATPgS_cat_gme_lower"]], [dwells["ATPgS_cat_gme_upper"]]],
        yerr=[[dwells["ATPgS_bind_gme_lower"]], [dwells["ATPgS_bind_gme_upper"]]],
        marker="o",
        markerfacecolor="none",
        capsize=3,
        color="C0",
        elinewidth=1.0,
        label="GME (0.95 CI)",
    )
    axes.ATPgS_dwell.fill_between(
        [0.0, max_feasible_dwell_ATPgS + 1.0],
        [max_feasible_dwell_ATPgS, -1.0],
        y2=100,  # somewhere in the distance
        alpha=0.25,
        color="k",
        label="Infeasible region",
    )
    axes.ATPgS_dwell.set_xlim(0, 20)
    axes.ATPgS_dwell.set_ylim(0, 50)
    axes.ATPgS_dwell.set_xlabel("Mean catalytic dwell (ms)", fontsize=8)
    axes.ATPgS_dwell.set_ylabel("Mean binding dwell (ms)", fontsize=8)
    axes.ATPgS_dwell.set_box_aspect(5 / 2)
    axes.ATPgS_dwell.set_anchor("S")
    axes.ATPgS_dwell.text(
        0.93,
        0.02,
        r"ATP$\gamma$S",
        transform=axes.ATPgS_dwell.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
    )

    max_feasible_dwell_ATP = np.ptp(df_ATP["Time"]) / np.ptp(df_ATP["Revo"]) / 3.0
    axes.ATP_dwell.errorbar(
        [dwells["ATP_short_msm"]],
        [dwells["ATP_cat_msm"]],
        xerr=[[dwells["ATP_short_msm_lower"]], [dwells["ATP_short_msm_upper"]]],
        yerr=[[dwells["ATP_cat_msm_lower"]], [dwells["ATP_cat_msm_upper"]]],
        marker="o",
        markerfacecolor="none",
        capsize=3,
        color="C1",
        elinewidth=1.0,
        label="MSM (0.95 CI)",
    )
    axes.ATP_dwell.errorbar(
        [dwells["ATP_short_gme"]],
        [dwells["ATP_cat_gme"]],
        xerr=[[dwells["ATP_short_gme_lower"]], [dwells["ATP_short_gme_upper"]]],
        yerr=[[dwells["ATP_cat_gme_lower"]], [dwells["ATP_cat_gme_upper"]]],
        marker="o",
        markerfacecolor="none",
        capsize=3,
        color="C0",
        elinewidth=1.0,
        label="GME (0.95 CI)",
    )
    axes.ATP_dwell.fill_between(
        [0.0, max_feasible_dwell_ATP + 1.0],
        [max_feasible_dwell_ATP, -1.0],
        y2=100,
        alpha=0.25,
        color="k",
        label="Infeasible region",
    )
    axes.ATP_dwell.set_xlim(0, 0.2)
    axes.ATP_dwell.set_ylim(0, 0.5)
    axes.ATP_dwell.set_xlabel("Mean short dwell (ms)", fontsize=8)
    axes.ATP_dwell.set_ylabel("Mean catalytic dwell (ms)", fontsize=8)
    axes.ATP_dwell.set_box_aspect(5 / 2)
    axes.ATP_dwell.set_anchor("S")
    axes.ATP_dwell.text(
        0.93,
        0.02,
        "ATP",
        transform=axes.ATP_dwell.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
    )

    _add_annotations(fig, axes, cutoff_line)
    return fig


if __name__ == "__main__":
    ### SETUP ###
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L.seed_everything(SEED)
    apply_plot_style()

    ### LOAD 1uM ATPgS EXPERIMENTAL DATA ###
    dt_ATPgS, _, _, states_ATPgS, _ = load_times_macrostates(
        "BMF1/ATPgS_1uM", device="cpu"
    )
    assert dt_ATPgS is not None
    df_ATPgS = pd.read_csv(RAW_FN_ATPgS, sep="\t")
    df_ATPgS["Time"] = df_ATPgS["Frame"] * dt_ATPgS
    df_ATPgS["State"] = states_ATPgS
    df_ATPgS["Angle"] = (df_ATPgS["Angle"] + DELTA) % 360

    ### LOAD 3mM ATP EXPERIMENTAL DATA ###
    dt_ATP, _, _, states_ATP, _ = load_times_macrostates("BMF1/ATP_3mM", device="cpu")
    assert dt_ATP is not None
    df_ATP = pd.read_csv(RAW_FN_ATP, sep="\t")
    df_ATP["Time"] = df_ATP["Frame"] * dt_ATP
    df_ATP["State"] = states_ATP
    df_ATP["Angle"] = (df_ATP["Angle"] + DELTA) % 360

    ### DWELL TIMES ###
    norm_CI_ppf_one_sided = -norm.ppf(0.5 - CI_PCT / 2.0).item()
    dwells = {  # these values are from Kobayashi paper
        "ATPgS_cat_cpd": 12.4,
        "ATPgS_cat_cpd_error": 0.5 * norm_CI_ppf_one_sided,
        "ATPgS_bind_cpd": 28.4,
        "ATPgS_bind_cpd_error": 1.0 * norm_CI_ppf_one_sided,
    }

    ### 1uM ATPgS mean dwell times ###
    Gs_ATPgS = torch.load(MAIN_RES_GS_FN_ATPgS, weights_only=True)
    dwells_ATPgS_mean = _get_even_odd_mean_dwells(
        Gs_ATPgS, dt_ATPgS, N_LAGS_TRUNC_ATPgS
    )
    dwells["ATPgS_cat_gme"] = dwells_ATPgS_mean[0]
    dwells["ATPgS_cat_msm"] = dwells_ATPgS_mean[1]
    dwells["ATPgS_bind_gme"] = dwells_ATPgS_mean[2]
    dwells["ATPgS_bind_msm"] = dwells_ATPgS_mean[3]

    ### 3mM ATP dwell times ###
    Gs_ATP = torch.load(MAIN_RES_GS_FN_ATP, weights_only=True)
    dwells_ATP_mean = _get_even_odd_mean_dwells(Gs_ATP, dt_ATP, N_LAGS_TRUNC_ATP)
    dwells["ATP_cat_gme"] = dwells_ATP_mean[0]
    dwells["ATP_cat_msm"] = dwells_ATP_mean[1]
    dwells["ATP_short_gme"] = dwells_ATP_mean[2]
    dwells["ATP_short_msm"] = dwells_ATP_mean[3]

    ### 1uM ATPgS bootstrap confidence intervals ###
    bootstrap_fns_ATPgS = matching_paths(BOOTSTRAP_DIR_ATPgS, BOOTSTRAP_GS_FN_ATPgS)
    print(f"{len(bootstrap_fns_ATPgS)} 1uM ATPgS bootstraps detected")
    bootstrap_dwell_buffer_ATPgS = np.empty(
        (len(bootstrap_fns_ATPgS), 4), dtype=np.float64
    )
    for i in range(len(bootstrap_fns_ATPgS)):
        Gs_bootstrap_ATPgS = torch.load(bootstrap_fns_ATPgS[i], weights_only=True)
        bootstrap_dwell_buffer_ATPgS[i] = np.array(
            _get_even_odd_mean_dwells(Gs_bootstrap_ATPgS, dt_ATPgS, N_LAGS_TRUNC_ATPgS)
        )
    dwells_ATPgS_lower, dwells_ATPgS_upper = get_bootstrap_curve_CI(
        bootstrap_dwell_buffer_ATPgS, CI_PCT
    )
    dwells["ATPgS_cat_gme_lower"] = dwells["ATPgS_cat_gme"] - dwells_ATPgS_lower[0]
    dwells["ATPgS_cat_msm_lower"] = dwells["ATPgS_cat_msm"] - dwells_ATPgS_lower[1]
    dwells["ATPgS_bind_gme_lower"] = dwells["ATPgS_bind_gme"] - dwells_ATPgS_lower[2]
    dwells["ATPgS_bind_msm_lower"] = dwells["ATPgS_bind_msm"] - dwells_ATPgS_lower[3]
    dwells["ATPgS_cat_gme_upper"] = dwells_ATPgS_upper[0] - dwells["ATPgS_cat_gme"]
    dwells["ATPgS_cat_msm_upper"] = dwells_ATPgS_upper[1] - dwells["ATPgS_cat_msm"]
    dwells["ATPgS_bind_gme_upper"] = dwells_ATPgS_upper[2] - dwells["ATPgS_bind_gme"]
    dwells["ATPgS_bind_msm_upper"] = dwells_ATPgS_upper[3] - dwells["ATPgS_bind_msm"]

    ### 3mM ATP bootstrap confidence intervals ###
    bootstrap_fns_ATP = matching_paths(BOOTSTRAP_DIR_ATP, BOOTSTRAP_GS_FN_ATP)
    print(f"{len(bootstrap_fns_ATP)} 3mM ATP bootstraps detected")
    bootstrap_dwell_buffer_ATP = np.empty((len(bootstrap_fns_ATP), 4), dtype=np.float64)
    for i in range(len(bootstrap_fns_ATP)):
        Gs_bootstrap_ATP = torch.load(bootstrap_fns_ATP[i], weights_only=True)
        bootstrap_dwell_buffer_ATP[i] = np.array(
            _get_even_odd_mean_dwells(Gs_bootstrap_ATP, dt_ATP, N_LAGS_TRUNC_ATP)
        )
    dwells_ATP_lower, dwells_ATP_upper = get_bootstrap_curve_CI(
        bootstrap_dwell_buffer_ATP, CI_PCT
    )
    dwells["ATP_cat_gme_lower"] = dwells["ATP_cat_gme"] - dwells_ATP_lower[0]
    dwells["ATP_cat_msm_lower"] = dwells["ATP_cat_msm"] - dwells_ATP_lower[1]
    dwells["ATP_short_gme_lower"] = dwells["ATP_short_gme"] - dwells_ATP_lower[2]
    dwells["ATP_short_msm_lower"] = dwells["ATP_short_msm"] - dwells_ATP_lower[3]
    dwells["ATP_cat_gme_upper"] = dwells_ATP_upper[0] - dwells["ATP_cat_gme"]
    dwells["ATP_cat_msm_upper"] = dwells_ATP_upper[1] - dwells["ATP_cat_msm"]
    dwells["ATP_short_gme_upper"] = dwells_ATP_upper[2] - dwells["ATP_short_gme"]
    dwells["ATP_short_msm_upper"] = dwells_ATP_upper[3] - dwells["ATP_short_msm"]

    fig = make_figure(df_ATPgS, df_ATP, dt_ATPgS, dt_ATP, Gs_ATPgS, Gs_ATP, dwells)
    fig.savefig(RES_DIR / FIG_FN, bbox_inches="tight")
    print(f"BMF1 figure saved to {RES_DIR / FIG_FN!s}")

    with open(RES_DIR / DWELL_FN, "w") as f:
        json.dump(dwells, f)
