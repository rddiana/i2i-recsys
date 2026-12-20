"""Evaluate full pools, select tree count and compare score ensembles."""

from rank import CONFIG, ROOT, DATA, features, CatBoostRanker, np, pd
from catboost import Pool
from fusion import bounds
from numba import njit
import json


@njit
def ndcg(score, ids, hit, total, edges):
    out = np.zeros(len(edges) - 1)
    discounts = 1.0 / np.log2(np.arange(2, 12))
    for j in range(len(out)):
        a, b = edges[j], edges[j + 1]
        for i in range(a, b):
            if hit[i]:
                rank = 0
                for other in range(a, b):
                    if score[other] > score[i] or (
                        score[other] == score[i] and ids[other] < ids[i]
                    ):
                        rank += 1
                        if rank == 10:
                            break
                if rank < 10:
                    out[j] += discounts[rank]
        out[j] /= discounts[: min(10, total[a])].sum()
    return out


def normalize(score, edges):
    n = np.diff(edges)
    means = np.add.reduceat(score, edges[:-1]) / n
    centered = score - np.repeat(means, n)
    scale = np.sqrt(np.add.reduceat(centered**2, edges[:-1]) / n)
    return centered / np.repeat(np.maximum(scale, 1e-8), n)
