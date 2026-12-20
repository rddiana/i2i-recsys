"""Compare complete rankings only after checking query identity and relevance sets."""

from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from common import Buffer, ROOT, REPORTS, DATA, DAYS
from ranking.src.verify import check

NAMES = ("graph", "als", "tower", "ranking")


def targets(name, day):
    for worker in range(4):
        b = Buffer(DATA / f"{name}{day}_{worker}.bin")
        while b:
            if name == "tower":
                n, count = b.take(2)
                b.take(8 * int(n))
                for _ in range(count):
                    _, u, i, _, size = b.take(5)
                    b.take(3 * int(size))
                    b.array()
                    yield u, i, tuple(b.array())
            else:
                _, u, i = b.take(3)
                if name == "profiles":
                    b.take(5)
                labels = tuple(b.array())
                if name != "profiles":
                    b.array()
                yield u, i, labels


def compare():
    table = []
    for d in DAYS:
        original = list(targets("profiles", d))
        for name in NAMES[:-1]:
            assert list(targets(name, d)) == original, (name, d)
        for name in NAMES:
            df = pd.read_pickle(DATA / f"{name}_metrics.pkl")
            part = df[df.day == d]
            assert list(zip(part.buyer, part.anchor, part.targets)) == [
                (u, i, len(y)) for u, i, y in original
            ]
            table.append(
                [
                    name,
                    d,
                    len(original),
                    sum(map(lambda z: len(z[2]), original)),
                    part.recall.mean(),
                    part.ndcg.mean(),
                ]
            )
        print("Matched full targets for", d, len(original), flush=True)
    daily = pd.DataFrame(
        table, columns=["model", "day", "queries", "relevant", "Recall@100", "NDCG@10"]
    )
    daily.to_csv(REPORTS / "daily.csv", index=False)
    results = (
        daily.groupby("model")[["Recall@100", "NDCG@10"]]
        .mean()
        .sort_values("NDCG@10", ascending=False)
    )
    results.to_csv(REPORTS / "comparison.csv")
    print(results, flush=True)
    best = results.index[0]
    source = REPORTS / f"{best}.csv"
    check(source)
    shutil.copyfile(source, ROOT / "answer.csv")
    print("Selected", best, flush=True)


if __name__ == "__main__":
    compare()
