"""scripts/train/toys_revision.py

GME parameterization on revision toy-model data.
Uses same rates as `scripts/preprocess/toys_original.py`;
samples a larger number of short trajectories.
This script takes about 5 min to run.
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
    reshape_trajs,
)

### CONFIGURATIONS ###
N_STEPS = (256, 1024)  # total observation times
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
                ndir = resdir / f"N{n}"
                ndir.mkdir(parents=True, exist_ok=True)
                data = reshape_trajs(str(setup_name), trajs, n, N_ITERS)
                if N_LAGS_TRUNC < 1 or any(
                    N_LAGS_TRUNC >= len(record)
                    for records in data
                    for record in records
                ):
                    raise ValueError(
                        "N_LAGS_TRUNC must be positive and shorter than each record."
                    )

                sample_iter = tqdm(range(len(data)), desc=f"Samples {n}", leave=False)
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
