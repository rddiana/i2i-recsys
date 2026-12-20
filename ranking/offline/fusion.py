"""Tune rank fusion on T-48h. Never use T-24h labels to set weights."""

import numpy as np
import pandas as pd
from numba import njit
from eda import ROOT, DATA

DT = np.dtype(
    [("q", "i4"), ("item", "i4"), ("total", "i4"), ("hit", "i4"), ("x", "f4", 34)]
)
NAMES = ["regional", "local", "personal", "anchor", "seeds", "als", "item2vec"]
BASE = np.array([1.0, 1.3, 3.0, 2.4, 0.7, 0.0, 0.0])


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


@njit
def recall(weights, ranks, ids, hit, total, edges):
    # Only the ranks of relevant items are needed during search.
    result = 0.0
    for j in range(len(edges) - 1):
        a, b = edges[j], edges[j + 1]
        for i in range(a, b):
            if not hit[i]:
                continue
            score = 0.0
            for k in range(7):
                score += weights[k] * ranks[i, k]
            if score <= 0:
                continue
            better = 0
            for other in range(a, b):
                val = 0.0
                for k in range(7):
                    val += weights[k] * ranks[other, k]
                if val > score or (val == score and ids[other] < ids[i]):
                    better += 1
                    if better == 100:
                        break
            if better < 100:
                result += 1.0 / total[i]
    return result / (len(edges) - 1)


def tune(day=2):
    blocks = []
    for r in batches(day):
        s = r[r["q"] % 5 == 0]
        blocks.append(s)
    r = np.concatenate(blocks)
    args = (
        np.ascontiguousarray(r["x"][:, 25:32]),
        r["item"].copy(),
        r["hit"].copy(),
        r["total"].copy(),
        bounds(r["q"]),
    )
    print("tuning queries", len(args[-1]) - 1, flush=True)
    records = []

    def objective(w):
        value = recall(w, *args)
        records.append([*w, value])
        return value

    best = BASE.copy()
    objective(best)
    best[5:] = 1
    value = objective(best)
    for _ in range(2):
        for j in [2, 4, 3, 5, 6, 0, 1]:
            for z in [0.0, 0.15, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0]:
                w = best.copy()
                w[j] = z
                trial = objective(w)
                if trial > value:
                    value, best = trial, w
    print("best", best, value, flush=True)
    pd.DataFrame(records, columns=NAMES + ["recall"]).to_csv(
        ROOT / f"search{day}.csv", index=False
    )
    return best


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


def materialize():
    best = tune()
    configs = {
        "tuned": best,
        "expanded": BASE,
        "base_plus_als": BASE + [0, 0, 0, 0, 0, 1, 0],
        "base_plus_i2v": BASE + [0, 0, 0, 0, 0, 0, 1],
        "equal_latent": BASE + [0, 0, 0, 0, 0, 1, 1],
        "no_latent": best * np.array([1, 1, 1, 1, 1, 0, 0]),
    }
    for day in [3, 2, 1, 0]:
        files = {
            name: open(DATA / f"{name}{day}.bin", "wb")
            for name in configs
            if day <= 1 or name == "tuned"
        }
        for r in batches(day):
            for name, f in files.items():
                select(r, configs[name]).tofile(f)
        for f in files.values():
            f.close()
        print("selected", day, flush=True)


if __name__ == "__main__":
    materialize()
