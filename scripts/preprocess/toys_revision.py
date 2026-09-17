"""scripts/preprocess/toys_revision.py

Script for revision toy-model data generation.
Uses same rates as `scripts/preprocess/toys_original.py`;
samples a larger number of short trajectories.
This script takes about 30 s to run.
"""

### IMPORTS ###
import json
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from gmex.markov_process import MarkovChain, MarkovJumpProcess
from gmex.utils import (
    GROUPS_FN,
    METADATA_FN,
    RATES_FN,
    STATE_LIST_FN,
    get_data_dir,
)

### CONFIGURATIONS ###
SEED = 42  # randomization seed for sampling trajectories
RATES: dict[str, torch.Tensor] = {
    "adversarial": torch.tensor(
        [
            [0.0, 0.5, 0.0, 1.0],
            [1.0, 0.0, 0.5, 0.0],
            [0.0, 1.0, 0.0, 0.5],
            [0.5, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    ),
    "schematic": torch.tensor(
        [
            [0.000, 0.125, 0.000, 0.250],
            [0.250, 0.000, 0.125, 0.000],
            [0.000, 0.250, 0.000, 0.500],
            [0.125, 0.000, 1.000, 0.000],
        ],
        dtype=torch.float64,
    ),
}  # original adversarial and schematic toy rates
N_STEPS = (1000, 10000)  # total observation times
N_ITERS = 64
N_MICRO = 4
DT = 1.0  # timestep for discretization
SHORT_TRAJ_LEN = 20  # record length for setup with many short trajectories
GROUPS = [[0], [1], [2, 3]]  # states 2 and 3 are coarse-grained together as before

DEVICE = "cpu"  # this turns out to be faster...
DATA_DIR = get_data_dir() / "toys_revision"
TRAJ_SETUPS = (
    ("long", 1, max(N_STEPS)),
    ("short", max(N_STEPS) // SHORT_TRAJ_LEN, SHORT_TRAJ_LEN),
)
METADATA: dict[str, Any] = {
    "outdir": None,
    "seed": None,
    "nmicro": N_MICRO,
    "nmacro": len(GROUPS),
    "ntraj": None,  # differs between short and long datasets
    "nsteps": None,  # differs between short and long datasets
    "dt": DT,
    "rates": None,
    "probs": None,
    "type": "Markov jump process",
    "comment": "CWJL: I filled this in manually. Timestep dt is in arbitrary units.",
}


if __name__ == "__main__":
    ### SETUP ###
    if sorted(state for group in GROUPS for state in group) != list(range(N_MICRO)):
        raise ValueError("GROUPS must partition all microscopic states.")
    if any(n % SHORT_TRAJ_LEN for n in N_STEPS):
        raise RuntimeError(
            f"SHORT_TRAJ_LEN {SHORT_TRAJ_LEN} must divide all elements of N_STEPS {N_STEPS}."
        )

    for toyname, rates in RATES.items():
        mjp = MarkovJumpProcess(device=DEVICE)
        mjp.parameterize_from_rates(rates.clone())
        mc = MarkovChain(
            torch.linalg.matrix_exp(DT * mjp.transition_rate_matrix()),
            DT,
            device=DEVICE,
        )
        assert isinstance(mc.L, torch.Tensor), "Expected homogeneous Markov chain."

        streams = np.random.SeedSequence(SEED).spawn(2)
        seeds = [
            int(stream.generate_state(1, dtype=np.uint64)[0]) for stream in streams
        ]

        ### SAMPLE TRAJECTORIES ###
        for (desc, ntraj, nsteps), seed in zip(TRAJ_SETUPS, seeds, strict=True):
            print(f"Sampling {desc} {toyname} trajectories...", flush=True)
            torch.random.manual_seed(seed)
            _, trajs = mc.sample(
                nsteps - 1, n_trajs=ntraj * N_ITERS, initial_state=None, verbose=True
            )
            trajs: NDArray[np.int64] = trajs.cpu().numpy()

            ### SAVE OUTPUTS ###
            outdir = DATA_DIR / toyname / desc
            outdir.mkdir(parents=True, exist_ok=True)
            (metadata := dict(METADATA)).update(
                {
                    "outdir": str(outdir),
                    "seed": seed,
                    "rates": str(outdir / RATES_FN),
                    "ntraj": ntraj * N_ITERS,
                    "nsteps": nsteps - 1,
                }
            )
            with open(outdir / METADATA_FN, "w") as f:
                json.dump(metadata, f)
            with open(outdir / GROUPS_FN, "w") as f:
                json.dump(GROUPS, f)
            with open(outdir / STATE_LIST_FN, "w") as f:
                json.dump(trajs.tolist(), f)
            torch.save(rates, outdir / RATES_FN)
            print(f"Saved {desc} {toyname} trajectories to {outdir}.")
