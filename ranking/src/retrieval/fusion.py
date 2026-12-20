"""Rank fusion shared by the three scoring variants."""

import numpy as np
from ..config import DATA

DT = np.dtype(
    [("q", "i4"), ("item", "i4"), ("total", "i4"), ("hit", "i4"), ("x", "f4", 34)]
)


def batches(day):
    for worker in range(4):
        rows = np.memmap(DATA / f"union{day}_{worker}.bin", dtype=DT, mode="r")
        # Process whole requests in bounded blocks.
        start = 0
        while start < len(rows):
            end = min(start + 400000, len(rows))
            while end < len(rows) and rows["q"][end] == rows["q"][end - 1]:
                end += 1
            r = rows[start:end].copy()
            if day:
                r["q"] += (day * 4 + worker) * 10000000
            yield r
            start = end


def bounds(q):
    return np.r_[0, np.flatnonzero(q[1:] != q[:-1]) + 1, len(q)]


def select(r, w):
    score = r["x"][:, 25:32].astype("float64") @ w
    idx = np.lexsort((r["item"], -score, r["q"]))
    q = r["q"][idx]
    pos = np.arange(len(q))
    pos -= np.maximum.accumulate(np.where(np.r_[True, q[1:] != q[:-1]], pos, 0))
    idx = idx[(pos < 100) & (score[idx] > 0)]
    a = r[idx]
    a["x"][:, 21] = score[idx]
    return a
