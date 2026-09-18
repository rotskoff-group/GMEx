"""scripts/postprocess/toys_benchmark.py

Benchmark mirror-descent-based GME parameterizations against ground truth.
Compares naive baselines from normalization and inversion.
"""

### IMPORTS ###
import numpy as np
import torch
from numpy.typing import NDArray
from utils import apply_plot_style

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
N_STEPS_PROPAGATORS = (int(1e3), int(1e4))  # total observation times for propagators
N_STEPS_LIM_DIST = tuple(
    int(i * 1e2) for i in range(1, 11)
)  # total observation times for stationary distribution
N_ITERS_ORIGINAL = 10  # for comparing G parameterizations
N_ITERS_REVISION = 64  # for comparing U parameterizations
N_LAGS_TRUNC_ORIGINAL = 3  # maximum lag for G estimates
N_LAGS_TRUNC_REVISION = 10  # maximum lag for U estimates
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
    if n_steps not in N_STEPS_PROPAGATORS:
        raise ValueError(f"Invalid `n_steps`: {n_steps}.")
    if not 0 <= index < N_ITERS_REVISION:
        raise ValueError(
            f"Iteration index {index} out of range [0, {N_ITERS_REVISION})."
        )

    dirname = RES_DIR_REVISION / toy_name / setup_name / n_power10_tag(n_steps)
    mirror_Us = torch.load(dirname / REP_US_FN.format(rep=index), weights_only=True)
    naive_Us = torch.load(
        dirname / REP_US_NAIVE_FN.format(rep=index, weights_only=True)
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
    if n_steps not in N_STEPS_PROPAGATORS:
        raise ValueError(f"Invalid `n_steps`: {n_steps}.")
    if not 0 <= index < N_ITERS_ORIGINAL:
        raise ValueError(
            f"Iteration index {index} out of range [0, {N_ITERS_ORIGINAL})."
        )

    dirname = RES_DIR_ORIGINAL / toy_name / n_power10_tag(n_steps)
    mirror_Gs = torch.load(dirname / REP_GS_FN.format(rep=index), weights_only=True)
    naive_Gs = torch.load(
        dirname / REP_GS_NAIVE_FN.format(rep=index, weights_only=True)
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
        first dimension indexes observation layouts long-1e3, short-1e3, long-1e4, and short-1e4;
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

    shape = (N_ITERS_REVISION, len(N_STEPS_PROPAGATORS) * len(SETUP_NAMES), 2, n_lags)
    errors_U: NDArray[np.float64] = np.empty(shape, dtype=np.float64)
    errors_K: NDArray[np.float64] = np.empty(shape, dtype=np.float64)
    for sample_index, n_steps in enumerate(N_STEPS_PROPAGATORS):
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
        first dimension indexes observation times 1e3 (0) and 1e4 (1),
        second dimension indexes mirror descent (0) and naive inversion (1),
        and third dimension indexes lags 1-2.
    valid_G_naive : NDArray[np.bool]
        True where naive G estimates have finite, nonnegative entries and
        columns summing to one (rtol=1e-5, atol=1e-8, as in
        `check_column_stochastic_matrix`). Errors include invalid estimates.
        Zeroth dimension indexes iterations 0-9,
        first dimension indexes observation times 1e3 (0) and 1e4 (1),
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

    shape = (N_ITERS_ORIGINAL, len(N_STEPS_PROPAGATORS), 2, N_LAGS_TRUNC_ORIGINAL)
    errors_G: NDArray[np.float64] = np.empty(shape, dtype=np.float64)
    valid_G_naive: NDArray[np.bool] = np.empty(
        (N_ITERS_ORIGINAL, len(N_STEPS_PROPAGATORS), N_LAGS_TRUNC_ORIGINAL),
        dtype=np.bool,
    )
    for sample_index, n_steps in enumerate(N_STEPS_PROPAGATORS):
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


if __name__ == "__main__":
    apply_plot_style(r"\usepackage{amsfonts,amssymb}")
