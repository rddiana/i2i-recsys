"""Common I/O and binary contracts. Every path produces its own top 100."""

from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("I2I_CACHE", ROOT / "cache")).resolve()
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
DAYS = (3, 2, 1)


class Buffer:
    def __init__(self, path):
        self.data = np.fromfile(path, dtype="<i4")
        self.pos = 0

    def __bool__(self):
        return self.pos < len(self.data)

    def take(self, n):
        start = self.pos
        self.pos += int(n)
        assert 0 <= start <= self.pos <= len(self.data)
        return self.data[start : self.pos]

    def array(self):
        return self.take(self.take(1)[0])


def write_answer(name, results):
    q = pd.read_parquet(DATA / "requests.parquet").reset_index(drop=True)
    assert len(results) == len(q)
    q["item_ids"] = [" ".join(map(str, results[i][:10])) for i in range(len(q))]
    q[["request_id", "item_ids"]].to_csv(
        REPORTS / f"{name}.csv", index=False, lineterminator="\n"
    )


def measure(targets, ranked):
    assert targets and len(ranked) <= 100 and len(ranked) == len(set(ranked))
    recall = len(set(ranked) & targets) / len(targets)
    dcg = sum(DISCOUNT[k] for k, i in enumerate(ranked[:10]) if i in targets)
    return recall, dcg / IDEAL[min(10, len(targets)) - 1]


DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.cumsum(DISCOUNT)


def save_scores(name, records):
    df = pd.DataFrame(
        records, columns=["day", "qid", "buyer", "anchor", "targets", "recall", "ndcg"]
    )
    df.to_pickle(DATA / f"{name}_metrics.pkl")
    print(df.groupby("day")[["recall", "ndcg"]].mean(), flush=True)


def native_results(name):
    records = []
    test = {}
    for day in (*DAYS, 0):
        for worker in range(4):
            stream = Buffer(DATA / f"{name}{day}_{worker}.bin")
            while stream:
                q, u, i = stream.take(3)
                labels = set(stream.array())
                ids = stream.array()
                if day:
                    records.append((day, q, u, i, len(labels), *measure(labels, ids)))
                else:
                    test[q] = ids
    write_answer(name, test)
    save_scores(name, records)
