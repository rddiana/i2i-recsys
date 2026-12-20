"""Training and time-based scoring for the repeat/discovery branch."""

import numpy as np
import lightgbm as lgb
from common import Buffer, DATA, DAYS, measure, save_scores
from ranking.src.features import features, raw
from ranking.src.retrieval.fusion import bounds
from ranking.src.rankers.base import normalize
from ranking.src.rankers.repeat import score
from ranking.src.config import MODELS


def profiles(day):
    prefix = "profiles" if day <= 3 else "old_profiles"
    for worker in range(4):
        b = Buffer(DATA / f"{prefix}{day}_{worker}.bin")
        while b:
            q, user, item = b.take(3)
            profile = b.take(5).view("f4")
            yield q, user, item, profile, set(b.array())


def matrix(day, mask=None):
    rows, x = features(day, mask, early=day in (2, 3))
    edges = bounds(rows["q"])
    keys = rows["q"][edges[:-1]]
    keep = set(keys)
    meta = [p for p in profiles(day) if p[0] in keep]
    assert np.array_equal(keys, [p[0] for p in meta])
    profile = np.zeros((len(keys), 7), dtype="f4")
    profile[:, 2:] = np.stack([p[3] for p in meta])
    return rows, x, np.repeat(profile, np.diff(edges), axis=0), meta, edges


def fit_heads():
    days = (6, 5, 4)
    ids = np.concatenate([np.unique(r["q"][r["hit"] == 1]) for r in map(raw, days)])
    sample = np.random.default_rng(42).permutation(ids)[:12000]
    parts = [matrix(d, np.isin(raw(d)["q"], sample))[:3] for d in days]
    r, x, profile = [np.concatenate(col) for col in zip(*parts)]
    seen = x[:, 0] > 0
    for name, m in [("repeat", seen), ("discovery", ~seen)]:
        design = np.column_stack((x[m], profile[m, 2:]))
        params = dict(
            objective="binary",
            num_leaves=24,
            learning_rate=0.10,
            min_data_in_leaf=80,
            lambda_l2=3,
            seed=42,
            deterministic=True,
            force_col_wise=True,
            num_threads=5,
            max_bin=63,
            verbosity=-1,
        )
        model = lgb.train(
            params, lgb.Dataset(design, label=r["hit"][m]), num_boost_round=85
        )
        (MODELS / f"{name}.lgb").write_text(model.model_to_string())


def evaluate():
    records = []
    for d in DAYS:
        rows, x, profile, meta, edges = matrix(d)
        baseline = np.load(DATA / f"components{d}.npy").mean(axis=1)
        preds = 0.8 * baseline + 0.2 * normalize(score(rows, x, profile, edges), edges)
        for (rid, u, i, _, truth), a, b in zip(meta, edges, edges[1:]):
            candidates = rows["item"][a:b]
            assert len(truth) == rows["total"][a]
            assert set(candidates) & truth == set(candidates[rows["hit"][a:b] > 0])
            ranked = candidates[np.lexsort((candidates, -preds[a:b]))]
            records.append((d, rid, u, i, len(truth), *measure(truth, ranked)))
        print("ranking", d, flush=True)
    save_scores("ranking", records)


if __name__ == "__main__":
    evaluate()
