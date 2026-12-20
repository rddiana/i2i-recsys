from eda import ROOT, DATA
from fusion import DT
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

SEQ = np.dtype([("q", "i4"), ("item", "i4"), ("x", "f4", 22)])
# name: loss, depth, maximum iterations, learning rate, L2, random seed
CONFIG = {
    "yeti": ("YetiRank:permutations=2", 6, 75, 0.09, 3, 42),
    "soft": ("QuerySoftMax", 6, 140, 0.12, 3, 42),
    "pair": ("PairLogit", 7, 110, 0.095, 5, 42),
    "deep": ("QuerySoftMax", 8, 110, 0.09, 8, 42),
    "shallow": ("QuerySoftMax", 5, 160, 0.15, 1, 42),
}


def raw(day, early=False):
    prefix = "early" if early and day in (2, 3) else "tuned"
    return np.memmap(DATA / f"{prefix}{day}.bin", dtype=DT, mode="r")


def features(day, mask=None, early=False):
    prefix = "earlyseq" if early and day in (2, 3) else "seq"
    rows = raw(day, early)
    target = rows if mask is None else rows[mask]
    x = np.empty((len(target), 56), dtype=np.float32)
    x[:, :34] = target["x"]
    start = offset = 0
    for worker in range(4):
        seq = np.memmap(DATA / f"{prefix}{day}_{worker}.bin", dtype=SEQ, mode="r")
        stop = start + len(seq)
        if day == 0:
            # Test IDs follow requests.parquet, not the segment scan order.
            block = rows[start:stop]
            a = np.lexsort((block["item"], block["q"]))
            b = np.lexsort((seq["item"], seq["q"]))
            idx = np.empty_like(a)
            idx[a] = b
            seq = seq[idx]
        for key in ["q", "item"]:
            assert np.array_equal(rows[key][start:stop], seq[key])
        part = seq if mask is None else seq[mask[start:stop]]
        x[offset : offset + len(part), 34:] = part["x"]
        offset += len(part)
        start = stop
    assert start == len(rows) and offset == len(target)
    return target, x


def sample(days):
    parts = [raw(d) for d in days]
    ids = np.unique(np.concatenate([r["q"][r["hit"] == 1] for r in parts]))
    selected = np.random.default_rng(42).permutation(ids)[:12000]
    samples = [features(d, np.isin(r["q"], selected)) for d, r in zip(days, parts)]
    return tuple(np.concatenate(a) for a in zip(*samples))


def fit(data, name, trees=None):
    rows, x = data
    loss, depth, n, lr, l2, seed = CONFIG[name]
    model = CatBoostRanker(
        loss_function=loss,
        depth=depth,
        iterations=trees or n,
        learning_rate=lr,
        l2_leaf_reg=l2,
        random_seed=seed,
        thread_count=5,
        verbose=50,
        allow_writing_files=False,
    )
    return model.fit(x, rows["hit"], group_id=rows["q"])


def search(names):
    data = sample([3, 2])
    for name in names:
        print(name, flush=True)
        model = fit(data, name)
        model.save_model(str(DATA / f"val_{name}.cbm"))


if __name__ == "__main__":
    search(CONFIG)
