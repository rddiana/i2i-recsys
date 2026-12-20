"""Independent check against the original Parquet files."""

from .config import ROOT, DATA, KEY, PAIR, pd, pq
import numpy as np


def audit():
    q = pd.read_parquet(DATA / "requests.parquet")
    pairs = []
    users = q.user_id.unique()
    for b in pq.ParquetFile(DATA / "history.parquet").iter_batches(
        500000, columns=PAIR + ["event_type"]
    ):
        df = b.to_pandas()
        df = df[df.user_id.isin(users)]
        pairs.append(df[df.event_type == "first_text_message"][PAIR])
    pd.concat(pairs).drop_duplicates().to_parquet(DATA / "blocked.parquet", index=False)


def check(path=ROOT / "answer.csv"):
    q = pd.read_parquet(DATA / "requests.parquet")
    ans = pd.read_csv(path, keep_default_na=False)
    assert list(ans) == ["request_id", "item_ids"] and ans.request_id.equals(
        q.request_id
    )
    c = pd.read_parquet(DATA / "catalog.parquet")
    assert c.item_id.is_unique
    z = q.join(c.set_index("item_id")[KEY], on="anchor_item_id")
    z["item_id"] = ans.item_ids.str.split()
    z = z.explode("item_id").dropna(subset=["item_id"])
    z["item_id"] = z.item_id.astype("int32")
    assert not z.duplicated(["request_id", "item_id"]).any()
    assert not (z.item_id == z.anchor_item_id).any()
    assert len(z.merge(c, on=["item_id", *KEY])) == len(z)
    assert z.merge(pd.read_parquet(DATA / "blocked.parquet"), on=PAIR).empty
    sizes = c.groupby(KEY).size()
    possible = q.join(c.set_index("item_id")[KEY], on="anchor_item_id").join(
        sizes.rename("n"), on=KEY
    )
    counts = ans.item_ids.str.split().str.len()
    print(
        "short",
        sum(counts < 10),
        "with >=11 items",
        sum((counts < 10) & (possible.n >= 11)),
    )
    assert counts.max() <= 10
    print("verified", len(q), len(z), (path).stat().st_size)
