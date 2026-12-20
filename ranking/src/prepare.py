from .config import DATA, KEY, TIME, pq, pd, ROOT, unpack
import numpy as np
from collections import Counter


def split(name):
    counts = Counter()
    files = [open(DATA / f"{name}{i}.bin", "wb") for i in range(64)]
    for batch in pq.ParquetFile(DATA / f"{name}.parquet").iter_batches(500000):
        df = batch.to_pandas().dropna(subset=KEY).fillna(0)
        df["region_id"] = df.region_id.astype("int32")
        cols = ["item_id", "microcat_id", "region_id", "location_id"]
        if name == "history":
            counts.update(df.event_type.value_counts().to_dict())
            df["seconds"] = df[TIME] // 1000000
            df["event"] = df.event_type.map(
                {"view": 0, "favorite": 1, "first_text_message": 2}
            )
            cols += ["user_id", "seconds", "event"]
        b = (df.microcat_id ^ df.region_id).to_numpy() % 64
        order = np.argsort(b, kind="stable")
        arr = df[cols].to_numpy(dtype=np.int32)[order]
        for f, chunk in zip(
            files, np.split(arr, np.bincount(b, minlength=64).cumsum()[:-1])
        ):
            f.write(chunk.tobytes())
    for f in files:
        f.close()
    print(name, counts)


def queries():
    q = pd.read_parquet(DATA / "requests.parquet")
    c = pd.read_parquet(DATA / "catalog.parquet")
    q = q.join(
        c[c.item_id.isin(q.anchor_item_id)].set_index("item_id"), on="anchor_item_id"
    )
    assert q.request_id.is_unique and not q.isna().any().any()
    q["id"] = np.arange(len(q))
    q["t"] = q.anchor_view_offset_us // 1000000
    q[["anchor_item_id", *KEY, "location_id", "user_id", "t", "id"]].to_numpy(
        dtype="int32"
    ).tofile(DATA / "q.bin")
    print(q.nunique(), q.t.describe(), c.isna().sum())


def compile_stage(name, workers):
    import os
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    compiler_input = ROOT / "src" / name
    exe = DATA / (compiler_input.stem + (".exe" if os.name == "nt" else ""))
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            compiler_input.name,
            "-o",
            os.path.relpath(exe, compiler_input.parent),
        ],
        cwd=compiler_input.parent,
        check=True,
    )

    def worker(i):
        subprocess.run([str(exe), str(i), str(workers)], cwd=DATA, check=True)

    with ThreadPoolExecutor(min(2, workers)) as pool:
        list(pool.map(worker, range(workers)))


def prepare():
    from .verify import audit
    from .retrieval.fusion import batches, select

    unpack()
    split("catalog")
    split("history")
    queries()
    audit()
    compile_stage("retrieval/index.cpp", 4)
    weights = np.array([1.0, 1.3, 6.0, 2.4, 3.0, 3.0, 1.0])
    with (DATA / "tuned0.bin").open("wb") as target:
        for batch in batches(0):
            select(batch, weights).tofile(target)
    compile_stage("retrieval/sequence.cpp", 4)
    compile_stage("profiles.cpp", 1)
