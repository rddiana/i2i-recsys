"""Three temporal folds. Use a single frozen model for two successive earlier days."""

import json
import gc
import lightgbm as lgb
from rank import ROOT, DATA, features, raw, fit, sample, CatBoostRanker, np, pd
from compare import normalize, bounds, ndcg
from finalize import chosen

EXTRA = ["rank_xendcg", "binary"]
NAMES = list(chosen()) + EXTRA
TRAIN = {"early": [6, 5, 4], "late": [6, 5, 4, 3, 2], "final": [6, 5, 4, 3, 2, 1]}


def cat_fit(stage, names):
    days = {"early": [5, 4], "late": [3, 2], "final": [3, 2, 1]}[stage]
    data = sample(days)
    for name in names:
        print(stage, name, flush=True)
        model = fit(data, name, chosen()[name])
        model.save_model(str(cat_file(stage, name)))


def cat_file(stage, name):
    if stage == "final":
        return ROOT.parent / "models" / f"{name}.cbm"
    prefix = "val" if stage == "late" else "frozen"
    return DATA / f"{prefix}_{name}.cbm"


def extra_file(stage, name):
    return (
        ROOT.parent / "models" / f"{name}.lgb"
        if stage == "final"
        else DATA / f"{stage}_{name}.lgb"
    )


def extended(stage):
    days = TRAIN[stage]
    ids = []
    for d in days:
        r = raw(d)
        ids.append(np.unique(r["q"][r["hit"] == 1]))
    keep = np.random.default_rng(42).permutation(np.concatenate(ids))[:48000]
    print(stage, "available", sum(map(len, ids)), "selected", len(keep), flush=True)
    # Preallocate and fill one day at a time to bound peak RAM.
    x = np.empty((100 * len(keep), 56), dtype=np.float32)
    y = np.empty(len(x), dtype=np.int8)
    sizes = []
    pos = 0
    for d in days:
        rows, values = features(d, np.isin(raw(d)["q"], keep))
        n = len(rows)
        x[pos : pos + n] = values
        y[pos : pos + n] = rows["hit"]
        sizes.extend(np.diff(bounds(rows["q"])))
        pos += n
        del rows, values
    assert len(sizes) == len(keep)
    print("training rows", pos, flush=True)
    dataset = lgb.Dataset(
        x[:pos],
        label=y[:pos],
        group=sizes,
        params={"max_bin": 63, "min_data_in_leaf": 250, "num_threads": 5},
    )
    dataset.construct()
    del x, y
    gc.collect()
    for name in EXTRA:
        params = dict(
            objective=name,
            num_leaves=31,
            learning_rate=0.075,
            min_data_in_leaf=250,
            lambda_l2=5,
            feature_fraction=0.88,
            deterministic=True,
            force_col_wise=True,
            seed=42,
            num_threads=5,
            max_bin=63,
            verbosity=-1,
        )
        print(stage, name, flush=True)
        model = lgb.train(params, dataset, num_boost_round=125)
        extra_file(stage, name).write_text(model.model_to_string(), encoding="utf-8")


def predict_components(stage, x, edges, names):
    results = []
    for name in names:
        if name in EXTRA:
            m = lgb.Booster(
                model_str=extra_file(stage, name).read_text(encoding="utf-8")
            )
            score = m.predict(x, raw_score=True, num_threads=4)
        else:
            m = CatBoostRanker()
            m.load_model(str(cat_file(stage, name)))
            score = m.predict(x, ntree_end=chosen()[name], thread_count=4)
        results.append(normalize(score, edges))
    return np.array(results).T.copy()


def predict_day(day):
    stage = "early" if day > 1 else "late"
    rows, x = features(day, early=day > 1)
    scores = predict_components(stage, x, bounds(rows["q"]), NAMES)
    np.save(DATA / f"components{day}.npy", scores)
    print("predicted", day, flush=True)
