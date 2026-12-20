"""Join candidate features with event sequences, checking every key."""

from .config import DATA
from .retrieval.fusion import DT
import numpy as np

SEQ = np.dtype([("q", "i4"), ("item", "i4"), ("x", "f4", 22)])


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
