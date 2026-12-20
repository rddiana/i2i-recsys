"""Heavy offline training, isolated from the submission path."""

import numpy as np
from history_folds import compile_run
from fusion import batches, select
from experiment import DATA, cat_fit, extended, predict_day, chosen


def prepare_pools():
    # Fixed hyperparameters selected before each evaluation block.
    early = np.array([0.15, 0.8, 12.0, 3.0, 3.0, 3.0, 1.0])
    late = np.array([1.0, 1.3, 6.0, 2.4, 3.0, 3.0, 1.0])
    compile_run("index", 4)
    compile_run("older", 4)
    for d in [6, 5, 4, 3, 2, 1, 0]:
        with open(DATA / f"tuned{d}.bin", "wb") as target:
            for r in batches(d):
                select(r, early if d >= 4 else late).tofile(target)
        if d in (3, 2):
            with open(DATA / f"early{d}.bin", "wb") as target:
                for r in batches(d):
                    select(r, early).tofile(target)
    for program in ["sequence", "older_sequence", "early_sequence"]:
        compile_run(program, 2)


if __name__ == "__main__":
    prepare_pools()
    for stage in ("early", "late", "final"):
        cat_fit(stage, chosen())
        extended(stage)
    for d in (3, 2, 1):
        predict_day(d)
