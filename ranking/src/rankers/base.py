"""Baseline ensemble. Normalize scores per request before averaging."""

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRanker
from ..config import MODELS


def normalize(score, edges):
    n = np.diff(edges)
    means = np.add.reduceat(score, edges[:-1]) / n
    centered = score - np.repeat(means, n)
    scale = np.sqrt(np.add.reduceat(centered**2, edges[:-1]) / n)
    return centered / np.repeat(np.maximum(scale, 1e-8), n)


def booster(name, x):
    model = lgb.Booster(model_str=(MODELS / f"{name}.lgb").read_text())
    return model.predict(x, raw_score=True, num_threads=4)


def baseline(x, edges):
    result = np.zeros(len(x))
    for name in ("yeti", "soft", "pair", "deep", "shallow"):
        model = CatBoostRanker()
        model.load_model(str(MODELS / f"{name}.cbm"))
        result += normalize(model.predict(x, thread_count=4), edges)
    for name in ("rank_xendcg", "binary"):
        result += normalize(booster(name, x), edges)
    return result / 7
