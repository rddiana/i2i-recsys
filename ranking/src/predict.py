"""Run one scoring experiment and verify the resulting submission."""

from .rankers import repeat
import numpy as np
import pandas as pd
from .config import DATA, ROOT
from .features import features
from .retrieval.fusion import bounds
from .rankers.base import baseline, normalize
from .verify import check


def eligible(q, rows):
    pairs = pd.DataFrame(
        {"user_id": q.user_id.to_numpy()[rows["q"]], "item_id": rows["item"]}
    )
    banned = pd.read_parquet(DATA / "blocked.parquet")
    return (
        pairs.merge(banned.assign(ban=True), how="left", sort=False, validate="m:1")
        .ban.isna()
        .to_numpy()
    )


def rank():
    rows, x = features(0)
    q = pd.read_parquet(DATA / "requests.parquet").reset_index(drop=True)
    mask = eligible(q, rows)
    rows, x = rows[mask], x[mask]
    profile = np.fromfile(DATA / "profiles.bin", dtype="float32").reshape(len(q), 7)[
        rows["q"]
    ]
    edges = bounds(rows["q"])
    assert len(set(rows["q"][edges[:-1]])) == len(edges) - 1
    assert np.all(profile[:, 2] <= x[:, 22])
    extra = repeat.score(rows, x, profile, edges)
    score = 0.8 * baseline(x, edges) + 0.2 * normalize(extra, edges)
    assert np.isfinite(score).all()
    return q, rows, score


def export():
    q, rows, score = rank()
    order = np.lexsort((rows["item"], -score, rows["q"]))
    lists = [[] for _ in range(len(q))]
    for j in order:
        items = lists[rows["q"][j]]
        if len(items) < 10:
            items.append(str(rows["item"][j]))
    q["item_ids"] = [" ".join(a) for a in lists]
    path = ROOT / "answer.csv"
    temp = path.with_suffix(".partial")
    q[["request_id", "item_ids"]].to_csv(temp, index=False, lineterminator="\n")
    check(temp)
    temp.replace(path)
    print(path)
