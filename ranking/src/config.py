"""Read the three tables and profile timestamps and repeat contacts."""

from pathlib import Path
import shutil
import zipfile
import pandas as pd
import pyarrow.parquet as pq

import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("I2I_CACHE", ROOT.parent / "cache")).resolve()
MODELS = ROOT / "models"
ZIP = ROOT.parent / "archive" / "public_dataset.zip"
DAY = 86400_000_000
TIME = "event_time_offset_us"
KEY = ["microcat_id", "region_id"]
PAIR = ["user_id", "item_id"]


def unpack():
    DATA.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        for name in ("requests", "catalog", "history"):
            dest = DATA / f"{name}.parquet"
            (member,) = [f for f in z.infolist() if Path(f.filename).name == dest.name]
            with z.open(member) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, 2**20)
            table = pq.ParquetFile(dest)
            print(name, table.metadata.num_rows, table.schema_arrow.names)
            print(next(table.iter_batches(2)).to_pandas().to_string(index=False))
