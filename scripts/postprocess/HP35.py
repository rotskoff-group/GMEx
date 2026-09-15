"""scripts/postprocess/HP35.py

Analyze TCL-GME-DT models of the Lys24-Nle/Lys29-Nle HP35 trajectory from
S. Piana, K. Lindorff-Larsen, D.E. Shaw,
Protein folding kinetics and thermodynamics from atomistic simulation,
Proc. Natl. Acad. Sci. U.S.A. 109, 17845 (2012).
The trajectory was coarse-grained following the contact-based procedure of
# D. Nagel, S. Sartore, and G. Stock,
# Selecting features for Markov modeling: a case study of HP35,
# J. Chem. Theory Comput. 19, 3391 (2023).
This script takes about 1 hr to run.
"""

### IMPORTS ###
import json
import os
from collections.abc import Mapping, Sequence

import lightning as L
import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import ArrayLike, NDArray
from scipy.stats import expon, norm, sem
from scipy.stats import t as student
from tqdm import tqdm
from utils import (
    apply_plot_style,
    artist_bbox_in_figure,
    bbox_center,
    matching_paths,
    style_axes,
)

from gmex.markov_process import MarkovChain
from gmex.utils import (
    fpts_from_traj,
    get_bootstrap_curve_CI,
    get_data_dir,
    get_results_dir,
    load_times_macrostates,
)

### CONFIGURATIONS ###
DATA_DIR = get_data_dir() / "HP35"
RES_DIR = get_results_dir() / "HP35"  # directory for saving results
MAIN_RES_GS_FN = "HP35-M3-L64-TCL-Gs.pt"  # filename to save mean TCL-GME-DT propagators
BOOTSTRAP_DIR = RES_DIR / "bootstraps"  # directory for saving bootstrap results
BOOTSTRAP_GS_FN = (
    "HP35-M3-L32-TCL-Gs-BS*.pt"  # filename to save bootstrap TCL-GME-DT propagators
)
FPT_FN = "HP35-fpt.json"  # filename to save first-passage times from mean model
MFPT_FN = "HP35-mfpt.json"  # filename to save mean first passage times
FIG_FN = (
    "HP35-fig-no-ribbon.pdf"  # filename for HP35 figure without ribbon in panel (a)
)

RESAMPLING = 5  # we want a 1 ns timestep and MD trajectory is sampled every 200 ps
TAU_21_LAB_MEAN = (
    730  # mean experimental unfolded -> near-native first-passage time in ns
)
TAU_21_LAB_SE = 50  # experimental standard error of preceding
TAU_10_LAB = 70  # approximate experimental near-native -> native first-passage time
N_LAGS_TRUNC = 32  # TCL-GME-DT propagator plateaus at lag of 32 ns
N_TRAJ_FPT = 10000  # number of trajectories to simulate per first-passage time

SEED = 42  # randomization seed for FPT simulations
CI_PCT = 0.95  # confidence-interval width


def _broken_y(
    values: ArrayLike,
    low: tuple[float, float] = (0.0, 0.05),
    high: tuple[float, float] = (0.95, 1.0),
    gap: float = 0.08,
) -> NDArray[np.float64]:
    """Map two value intervals onto a split vertical axis.

    Parameters
    ----------
    values : array-like
        Values to map; values outside both intervals become NaN.
    low, high : tuple[float, float], optional
        Lower and upper visible intervals.
    gap : float, optional
        Fraction of the axis height separating the intervals.

    Returns
    -------
    ndarray
        Positions in the unit-height axis.
    """
    values = np.asarray(values)
    mapped = np.full(values.shape, np.nan, dtype=float)
    lower = (low[0] <= values) & (values <= low[1])
    upper = (high[0] <= values) & (values <= high[1])
    lower_height = 0.5 - gap / 2
    upper_start = 0.5 + gap / 2
    mapped[lower] = (values[lower] - low[0]) / (low[1] - low[0]) * lower_height
    mapped[upper] = (
        upper_start + (values[upper] - high[0]) / (high[1] - high[0]) * lower_height
    )
    return mapped


def _plot_propagators(ax: Axes, Gs: torch.Tensor) -> None:
    """Draw propagators with a break between the two visible value intervals.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis on which to draw.
    Gs : torch.Tensor
        Propagators indexed by lag and state pair.
    """
    Gs_y = Gs.reshape(Gs.shape[0], -1)[1:].cpu().numpy()
    ax.plot(
        torch.arange(1, Gs.shape[0]).cpu(), _broken_y(Gs_y), linewidth=0.5, color="C0"
    )
    ax.set_ylim(0, 1)
    yticks = np.array([0.0, 0.02, 0.04, 0.96, 0.98, 1.0])
    ax.set_yticks(_broken_y(yticks))
    ax.set_yticklabels(["0.00", "0.02", "0.04", "0.96", "0.98", "1.00"])
    for y in (0.5 - 0.08 / 2, 0.5 + 0.08 / 2):
        ax.plot(
            (-0.015, 0.015),
            (y - 0.015, y + 0.015),
            transform=ax.transAxes,
            color="k",
            linewidth=0.5,
            clip_on=False,
        )
    ax.set_ylabel(r"$\hat{G}^{(n)}_{ij}$", fontsize=8)
    ax.set_xlabel(r"Lagtime $n\tau$ (ns)", fontsize=8)
    ax.axvline(x=N_LAGS_TRUNC, linestyle="--", label="Cutoff", color="k", linewidth=0.5)
    ax.set_xlim(1, Gs.shape[0] - 1)
    ax.set_xticks(10 * np.arange(Gs.shape[0] // 10) + 10)
    ax.legend(fontsize=6, loc="center right")


def _plot_fpt_panel(
    ax: Axes,
    fpts: Mapping[str, Sequence[float]],
    pctiles: NDArray[np.float64],
    transition: str,
    xlabel: str,
    *,
    experimental_curve: Sequence[float],
    experimental_bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    experimental_linestyle: str | None = None,
    experimental_label: str = "_nolegend_",
) -> tuple[Line2D, Line2D]:
    """Draw first-passage CDF curves followed by their confidence bands.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis on which to draw.
    fpts : mapping of str to sequences of float
        Simulation samples and model curves with transition-specific keys.
    pctiles : ndarray
        Percentiles shared by model and experimental curves.
    transition : str
        Transition suffix in the data keys, either "21" or "10".
    xlabel : str
        Description of the transition and time units.
    experimental_curve : sequence of float
        Experimental first-passage times at each percentile.
    experimental_bounds : tuple of sequences of float, optional
        Lower and upper experimental confidence bounds.
    experimental_linestyle : str, optional
        Experimental line style; None uses the current plotting style.
    experimental_label : str, optional
        Label attached to the experimental curve.

    Returns
    -------
    simulation_line, experimental_line : matplotlib.lines.Line2D
        Curve handles for the panel-specific legends.
    """
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlim(0.1, 1e4)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("CDF", fontsize=8)

    simulation = fpts[f"sim_{transition}"]
    simulation_pctiles = np.arange(len(simulation)) / (len(simulation) - 1)
    (simulation_line,) = ax.plot(simulation, simulation_pctiles, color="C2", label="MD")
    models = [("msm", "C1"), ("gme", "C0")]
    for model, color in models:
        ax.plot(
            fpts[f"{model}_{transition}_mean"], pctiles, color=color, label="_nolegend_"
        )
    (experimental_line,) = ax.plot(
        experimental_curve,
        pctiles,
        color="k",
        linestyle=experimental_linestyle,
        label=experimental_label,
    )

    # All curves precede all bands, preserving their drawing order.
    for model, color in models:
        ax.fill_betweenx(
            pctiles,
            fpts[f"{model}_{transition}_lower"],
            fpts[f"{model}_{transition}_upper"],
            color=color,
            alpha=0.25,
            label="_nolegend_",
        )
    if experimental_bounds is not None:
        ax.fill_betweenx(
            pctiles,
            experimental_bounds[0],
            experimental_bounds[1],
            color="k",
            alpha=0.25,
            label="_nolegend_",
        )
    return simulation_line, experimental_line


def _label_panels(
    fig: Figure, propagator_ax: Axes, unfolded_ax: Axes, native_ax: Axes
) -> None:
    """Align panel labels with rendered ylabels and the tops of each row.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing the panels.
    propagator_ax : matplotlib.axes.Axes
        Upper-right propagator panel, defining the top row height.
    unfolded_ax, native_ax : matplotlib.axes.Axes
        Lower panels whose ylabels define the two label columns.
    """
    fig.draw_without_rendering()
    left_x = bbox_center(artist_bbox_in_figure(fig, unfolded_ax.yaxis.label))[0]
    right_x = bbox_center(artist_bbox_in_figure(fig, native_ax.yaxis.label))[0]
    top_y = propagator_ax.get_position().y1
    bottom_y = native_ax.get_position().y1
    for label, x, y in [
        ("(a)", left_x, top_y),
        ("(b)", right_x, top_y),
        ("(c)", left_x, bottom_y),
        ("(d)", right_x, bottom_y),
    ]:
        fig.text(x - 0.01, y, label, ha="center", va="center", fontsize=8)


def make_figure(
    Gs: torch.Tensor,
    fpts: Mapping[str, Sequence[float]],
    pctiles: NDArray[np.float64],
) -> Figure:
    """Build the HP35 figure from propagators and first-passage summaries.

    Parameters
    ----------
    Gs : torch.Tensor
        Propagators indexed by lag and state pair.
    fpts : mapping of str to sequences of float
        Simulation, model, and experimental first-passage summaries.
    pctiles : ndarray
        Percentiles shared by model and experimental curves.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with panels and annotations in their final positions.
    """
    fig, axes = plt.subplots(
        2, 2, figsize=(6, 3.5), gridspec_kw={"height_ratios": [1, 1]}
    )
    fig.subplots_adjust(wspace=1 / 3, hspace=1 / 2)
    style_axes(axes.flat)
    ribbon_ax, propagator_ax = axes[0]
    unfolded_ax, native_ax = axes[1]
    ribbon_ax.axis("off")

    _plot_propagators(propagator_ax, Gs)
    sim_21, _ = _plot_fpt_panel(
        unfolded_ax,
        fpts,
        pctiles,
        "21",
        r"Unfolded $\to$ near-native FPT (ns)",
        experimental_curve=fpts["lab_21_mean"],
        experimental_bounds=(fpts["lab_21_lower"], fpts["lab_21_upper"]),
    )
    msm_handle = (
        Patch(facecolor="C1", edgecolor="none", alpha=0.25),
        Line2D([0], [0], color="C1", lw=1.0),
    )
    gme_handle = (
        Patch(facecolor="C0", edgecolor="none", alpha=0.25),
        Line2D([0], [0], color="C0", lw=1.0),
    )
    lab_handle = (
        Patch(facecolor="k", edgecolor="none", alpha=0.25),
        Line2D([0], [0], color="k", lw=1.0),
    )
    unfolded_ax.legend(
        handles=[lab_handle, sim_21, msm_handle, gme_handle],
        labels=["$T$-jump\n(0.95 CI)", "MD", "MSM\n(0.95 CI)", "GME\n(0.95 CI)"],
        handler_map={tuple: HandlerTuple(ndivide=1)},
        fontsize=6,
        loc="upper left",
    )

    sim_10, lab_10 = _plot_fpt_panel(
        native_ax,
        fpts,
        pctiles,
        "10",
        r"Near-native $\to$ native FPT (ns)",
        experimental_curve=fpts["lab_10"],
        experimental_linestyle=":",
        experimental_label="$T$-jump\n(approx.)",
    )
    lab_md_legend = native_ax.legend(
        handles=[lab_10, sim_10],
        labels=["$T$-jump\n(approx.)", "MD"],
        fontsize=6,
        loc="upper left",
    )
    native_ax.add_artist(lab_md_legend)
    native_ax.legend(
        handles=[msm_handle, gme_handle],
        labels=["MSM\n(0.95 CI)", "GME\n(0.95 CI)"],
        handler_map={tuple: HandlerTuple(ndivide=1)},
        fontsize=6,
        loc="lower right",
    )

    _label_panels(fig, propagator_ax, unfolded_ax, native_ax)
    return fig


if __name__ == "__main__":
    ### SETUP ###
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L.seed_everything(SEED)
    apply_plot_style()

    ### FIRST-PASSAGE TIMES ###
    if FPT_FN in os.listdir(RES_DIR) and MFPT_FN in os.listdir(RES_DIR):
        with open(RES_DIR / FPT_FN, "r") as f:
            fpts = json.load(f)
        Gs = torch.load(RES_DIR / MAIN_RES_GS_FN, weights_only=True)
        pctiles = np.arange(N_TRAJ_FPT) / (N_TRAJ_FPT - 1)
    else:  # getting FPTs is expensive and sometimes I just need to adjust the figure
        fpts = {}
        mfpts = {}

        # unfortunately we have to use multiple loops because the buffer is huge
        bootstrap_fns = matching_paths(BOOTSTRAP_DIR, BOOTSTRAP_GS_FN)
        print(f"{len(bootstrap_fns)} bootstraps detected")
        bootstrap_fpt_buffer = np.empty(
            (len(bootstrap_fns), N_TRAJ_FPT), dtype=np.uint32
        )

        # get GME 2 -> 1 FPT CIs
        for i in tqdm(
            range(len(bootstrap_fns)), desc="GME 2 -> 1 FPT CIs", leave=False
        ):
            Gs = torch.load(bootstrap_fns[i], weights_only=True)
            gme = MarkovChain(Gs[: N_LAGS_TRUNC + 1], 1.0, device=device)
            bootstrap_fpt_buffer[i] = (
                gme.first_passage_times(2, 1, n_trajs=N_TRAJ_FPT)
                .cpu()
                .numpy()
                .astype("uint32")
            )

        mfpts_gme_21 = np.mean(bootstrap_fpt_buffer, axis=1)
        mfpts_gme_21_lower, mfpts_gme_21_upper = get_bootstrap_curve_CI(
            mfpts_gme_21[:, None], CI_PCT
        )
        mfpts["gme_21_lower"] = mfpts_gme_21_lower.item()
        mfpts["gme_21_upper"] = mfpts_gme_21_upper.item()
        del mfpts_gme_21, mfpts_gme_21_lower, mfpts_gme_21_upper

        fpts_gme_21_lower, fpts_gme_21_upper = get_bootstrap_curve_CI(
            bootstrap_fpt_buffer, CI_PCT
        )
        fpts["gme_21_lower"] = fpts_gme_21_lower.tolist()
        fpts["gme_21_upper"] = fpts_gme_21_upper.tolist()

        # get GME 1 -> 0 FPT CIs
        for i in tqdm(
            range(len(bootstrap_fns)), desc="GME 1 -> 0 FPT CIs", leave=False
        ):
            Gs = torch.load(bootstrap_fns[i], weights_only=True)
            gme = MarkovChain(Gs[: N_LAGS_TRUNC + 1], 1.0, device=device)
            bootstrap_fpt_buffer[i] = (
                gme.first_passage_times(1, 0, n_trajs=N_TRAJ_FPT)
                .cpu()
                .numpy()
                .astype("uint32")
            )

        mfpts_gme_10 = np.mean(bootstrap_fpt_buffer, axis=1)
        mfpts_gme_10_lower, mfpts_gme_10_upper = get_bootstrap_curve_CI(
            mfpts_gme_10[:, None], CI_PCT
        )
        mfpts["gme_10_lower"] = mfpts_gme_10_lower.item()
        mfpts["gme_10_upper"] = mfpts_gme_10_upper.item()
        del mfpts_gme_10, mfpts_gme_10_lower, mfpts_gme_10_upper

        fpts_gme_10_lower, fpts_gme_10_upper = get_bootstrap_curve_CI(
            bootstrap_fpt_buffer, CI_PCT
        )
        fpts["gme_10_lower"] = fpts_gme_10_lower.tolist()
        fpts["gme_10_upper"] = fpts_gme_10_upper.tolist()

        # get MSM 2 -> 1 FPT CIs
        for i in tqdm(
            range(len(bootstrap_fns)), desc="MSM 2 -> 1 FPT CIs", leave=False
        ):
            Gs = torch.load(bootstrap_fns[i], weights_only=True)
            msm = MarkovChain(Gs[1], 1.0, device=device)
            bootstrap_fpt_buffer[i] = (
                msm.first_passage_times(2, 1, n_trajs=N_TRAJ_FPT)
                .cpu()
                .numpy()
                .astype("uint32")
            )

        mfpts_msm_21 = np.mean(bootstrap_fpt_buffer, axis=1)
        mfpts_msm_21_lower, mfpts_msm_21_upper = get_bootstrap_curve_CI(
            mfpts_msm_21[:, None], CI_PCT
        )
        mfpts["msm_21_lower"] = mfpts_msm_21_lower.item()
        mfpts["msm_21_upper"] = mfpts_msm_21_upper.item()
        del mfpts_msm_21, mfpts_msm_21_lower, mfpts_msm_21_upper

        fpts_msm_21_lower, fpts_msm_21_upper = get_bootstrap_curve_CI(
            bootstrap_fpt_buffer, CI_PCT
        )
        fpts["msm_21_lower"] = fpts_msm_21_lower.tolist()
        fpts["msm_21_upper"] = fpts_msm_21_upper.tolist()

        # get MSM 1 -> 0 FPT CIs
        for i in tqdm(
            range(len(bootstrap_fns)), desc="MSM 1 -> 0 FPT CIs", leave=False
        ):
            Gs = torch.load(bootstrap_fns[i], weights_only=True)
            msm = MarkovChain(Gs[1], 1.0, device=device)
            bootstrap_fpt_buffer[i] = (
                msm.first_passage_times(1, 0, n_trajs=N_TRAJ_FPT)
                .cpu()
                .numpy()
                .astype("uint32")
            )

        mfpts_msm_10 = np.mean(bootstrap_fpt_buffer, axis=1)
        mfpts_msm_10_lower, mfpts_msm_10_upper = get_bootstrap_curve_CI(
            mfpts_msm_10[:, None], CI_PCT
        )
        mfpts["msm_10_lower"] = mfpts_msm_10_lower.item()
        mfpts["msm_10_upper"] = mfpts_msm_10_upper.item()
        del mfpts_msm_10, mfpts_msm_10_lower, mfpts_msm_10_upper

        fpts_msm_10_lower, fpts_msm_10_upper = get_bootstrap_curve_CI(
            bootstrap_fpt_buffer, CI_PCT
        )
        fpts["msm_10_lower"] = fpts_msm_10_lower.tolist()
        fpts["msm_10_upper"] = fpts_msm_10_upper.tolist()

        del bootstrap_fpt_buffer

        # get FPT means
        Gs = torch.load(RES_DIR / MAIN_RES_GS_FN, weights_only=True)

        gme = MarkovChain(Gs[: N_LAGS_TRUNC + 1], 1.0, device=device)
        fpts["gme_21_mean"] = gme.first_passage_times(2, 1, n_trajs=N_TRAJ_FPT).tolist()
        fpts["gme_10_mean"] = gme.first_passage_times(1, 0, n_trajs=N_TRAJ_FPT).tolist()
        mfpts["gme_21_mean"] = sum(fpts["gme_21_mean"]) / len(fpts["gme_21_mean"])
        mfpts["gme_10_mean"] = sum(fpts["gme_10_mean"]) / len(fpts["gme_10_mean"])

        msm = MarkovChain(Gs[1], 1.0, device=device)
        fpts["msm_21_mean"] = msm.first_passage_times(2, 1, n_trajs=N_TRAJ_FPT).tolist()
        fpts["msm_10_mean"] = msm.first_passage_times(1, 0, n_trajs=N_TRAJ_FPT).tolist()
        mfpts["msm_21_mean"] = sum(fpts["msm_21_mean"]) / len(fpts["msm_21_mean"])
        mfpts["msm_10_mean"] = sum(fpts["msm_10_mean"]) / len(fpts["msm_10_mean"])

        pctiles = np.arange(N_TRAJ_FPT) / (N_TRAJ_FPT - 1)
        norm_CI_ppf_one_sided = -norm.ppf(0.5 - CI_PCT / 2.0).item()
        fpts["lab_21_mean"] = expon.ppf(pctiles, scale=TAU_21_LAB_MEAN).tolist()
        fpts["lab_21_lower"] = expon.ppf(
            pctiles, scale=TAU_21_LAB_MEAN - norm_CI_ppf_one_sided * TAU_21_LAB_SE
        ).tolist()
        fpts["lab_21_upper"] = expon.ppf(
            pctiles, scale=TAU_21_LAB_MEAN + norm_CI_ppf_one_sided * TAU_21_LAB_SE
        ).tolist()
        fpts["lab_10"] = expon.ppf(pctiles, scale=TAU_10_LAB).tolist()

        student_CI_ppf_one_sided = lambda n: (
            -student.ppf(0.5 - CI_PCT / 2.0, n - 1).item()
        )
        _, _, _, traj, _ = load_times_macrostates(DATA_DIR, device=device)
        traj = torch.tensor(traj)
        fpts["sim_21"] = (fpts_from_traj(traj, 2, 1).cpu() / RESAMPLING).tolist()
        fpts["sim_10"] = (fpts_from_traj(traj, 1, 0).cpu() / RESAMPLING).tolist()
        mfpts["sim_21_mean"] = float(np.mean(fpts["sim_21"]))
        mfpts["sim_10_mean"] = float(np.mean(fpts["sim_10"]))
        mfpts["sim_21_err"] = float(
            student_CI_ppf_one_sided(len(fpts["sim_21"])) * sem(fpts["sim_21"])
        )
        mfpts["sim_10_err"] = float(
            student_CI_ppf_one_sided(len(fpts["sim_10"])) * sem(fpts["sim_10"])
        )
        del traj

        with open(RES_DIR / FPT_FN, "w") as f:
            json.dump(fpts, f)

        with open(RES_DIR / MFPT_FN, "w") as f:
            json.dump(mfpts, f)

    fig = make_figure(Gs, fpts, pctiles)
    fig.savefig(RES_DIR / FIG_FN, bbox_inches="tight")
    print(f"HP35 figure saved to {RES_DIR / FIG_FN!s}")
