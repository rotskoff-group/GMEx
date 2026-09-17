"""scripts/train/toys_revision.py

GME parameterization on revision toy-model data.
Uses same rates as `scripts/preprocess/toys_original.py`;
samples a larger number of short trajectories.
This script takes about 8 min to run.
"""

### IMPORTS ###
import json
from typing import Any

import torch
from tqdm import tqdm

from gmex.max_likelihood import get_Us_mle
from gmex.utils import (
    StateSeqDataset,
    get_data_dir,
    get_results_dir,
    get_split,
    load_times_macrostates,
    n_power10_tag,
)

### CONFIGURATIONS ###
N_STEPS = (1000, 10000)  # total observation times
N_ITERS = 64
N_LAGS_TRUNC = 10
OPTIMIZER: dict[str, Any] = {
    "tol": 1e-12,
    "min_entry": 1e-24,
    "eta": 0.1,
    "grad_clip": 1e3,
    "line_search": False,
    "max_iters": 10000000,
    "max_iters_proj": 1000000,
    "max_iters_ls": 50,  # ignored because no line search
    "ls_update": 0.5,  # ignored because no line search
    "armijo": 1e-9,  # ignored because no line search
    "reversible": False,
}
DEVICE = "cpu"  # this doesn't slow things down much

DATA_DIR = get_data_dir() / "toys_revision"
RES_DIR = get_results_dir() / "toys_revision"
TOY_NAMES = ["schematic", "adversarial"]
SETUP_NAMES = ["long", "short"]
REP_US_FN = "toy-Us-rep{rep}.pt"
REP_US_MD_FN = "toy-Us-rep{rep}-metadata.json"
REP_US_NAIVE_FN = "toy-Us-naive-rep{rep}.pt"


### HELPER ###
def _reshape_trajs(
    setup_name: str, trajs: list[list[int]], n: int
) -> list[list[list[int]]]:
    """Reshape data so that zeroth dimension indexes iterations.

    Parameters
    ----------
    setup_name : str
        `"long"` for long single trajectory and `"short"` for many short trajectories.
    trajs : list[list[int]]
        Records in iteration order with each iteration's records contiguous.
        Zeroth dimension indexes records, first dimension indexes times.
    n : int
        Desired number of observations per iteration including initial states.

    Returns
    -------
    list[list[list[int]]]
        Data reshaped so that zeroth dimension indexes iterations,
        first dimension indexes records, and second dimension indexes times.

    Raises
    ------
    ValueError
        If the setup, record layout, or requested observation budget is invalid.

    Notes
    -----
    Long trajectories are truncated to the first `n` observations.
    Complete short trajectories are selected in a block up to `n` total observations.
    """
    if setup_name not in ("long", "short"):
        raise ValueError(
            f"Unknown setup {setup_name!r}; expected `'long'` or `'short'`."
        )
    if n <= 0:
        raise ValueError("Observation budget `n` must be positive.")
    if not trajs:
        raise ValueError("At least one trajectory is required.")
    if len(trajs) % N_ITERS:
        raise ValueError(f"Number of records must be divisible by `N_ITERS` {N_ITERS}.")

    max_records_per_iteration = len(trajs) // N_ITERS
    if setup_name == "long":
        if max_records_per_iteration != 1:
            raise ValueError("`'long'` setup requires one trajectory per iteration.")
        if any(len(traj) < n for traj in trajs):
            raise ValueError("Observation budget exceeds `'long'` trajectory length.")
        return [[traj[:n]] for traj in trajs]

    record_length = len(trajs[0])
    if record_length == 0 or any(len(traj) != record_length for traj in trajs):
        raise ValueError("Short trajectories must all have same positive length.")
    if n % record_length:
        raise ValueError(
            f"Observation budget `n` must be divisible by `'short'` record length {record_length}."
        )
    n_records_per_iteration = n // record_length
    if n_records_per_iteration > max_records_per_iteration:
        raise ValueError("Observation budget exceeds available short trajectories.")
    return [
        trajs[start : start + n_records_per_iteration]
        for start in range(0, len(trajs), max_records_per_iteration)
    ]


if __name__ == "__main__":
    ### SETUP ###
    for toy_name in TOY_NAMES:
        for setup_name in SETUP_NAMES:
            datadir = DATA_DIR / str(toy_name) / str(setup_name)
            dt, _, _, trajs, nmacro = load_times_macrostates(datadir, device=DEVICE)
            assert dt is not None
            assert trajs is not None

            resdir = RES_DIR / str(toy_name) / str(setup_name)
            for n in N_STEPS:  # iterate over total observation times
                ndir = resdir / n_power10_tag(n)
                ndir.mkdir(parents=True, exist_ok=True)
                data = _reshape_trajs(str(setup_name), trajs, n)

                sample_iter = tqdm(
                    range(len(data)), desc=f"Samples {n:.0e}", leave=False
                )
                for i in sample_iter:  # iterate over replicates
                    dataset = get_split(
                        dt,
                        data=data[i],
                        train_frac=1.0,
                        context_length=1,
                        verbose=False,
                    )
                    assert isinstance(dataset, StateSeqDataset)
                    Cs = dataset.get_count_matrices(
                        max_lag=N_LAGS_TRUNC,
                        sample_interval=1,
                        bootstrap=False,
                        verbose=False,
                    )
                    lim_dist = torch.diag(Cs[0]) / Cs[0].sum()

                    Us_naive = Cs / Cs.sum(dim=1, keepdim=True)
                    torch.save(Us_naive, ndir / REP_US_NAIVE_FN.format(rep=str(i)))
                    del Us_naive

                    Us, Us_info = get_Us_mle(
                        Cs,
                        lim_dist,
                        **OPTIMIZER,
                        verbose=False,
                    )
                    if not all(info["converged"] for info in Us_info.values()):
                        raise RuntimeError(
                            f"Nonconverged fit in {setup_name} {toy_name} iteration {i}."
                        )
                    torch.save(Us, ndir / REP_US_FN.format(rep=str(i)))
                    with open(ndir / REP_US_MD_FN.format(rep=str(i)), "w") as f:
                        json.dump(Us_info, f)
                    del Cs, Us, Us_info
