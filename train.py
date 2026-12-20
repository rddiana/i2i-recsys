"""Single entry point for four independent recommendation systems."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from common import DATA, ROOT, REPORTS, MODELS, native_results, pd
from ranking.src.prepare import unpack, split, queries, compile_stage
from ranking.src.verify import audit, check


def prepare():
    unpack()
    split("catalog")
    split("history")
    queries()
    audit()
    pd.read_parquet(DATA / "blocked.parquet")[["user_id", "item_id"]].to_numpy(
        dtype="int32"
    ).tofile(DATA / "prior.bin")


def build():
    exe = DATA / ("study.exe" if os.name == "nt" else "study")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-march=native",
            "-O3",
            "main.cpp",
            "-o",
            os.path.relpath(exe, ROOT / "engine"),
        ],
        cwd=ROOT / "engine",
        check=True,
    )
    return exe


def native(exe, method):
    def worker(i):
        subprocess.run([str(exe), method, str(i)], cwd=DATA, check=True)

    with ThreadPoolExecutor(4) as executor:
        list(executor.map(worker, range(4)))


def train_ranking(exe):
    from ranking_eval import evaluate, fit_heads

    native(exe, "profiles")
    native(exe, "old_profiles")
    subprocess.run(
        [sys.executable, "train.py"], cwd=ROOT / "ranking" / "offline", check=True
    )
    fit_heads()
    evaluate()
    compile_stage("profiles.cpp", 1)
    from ranking.src.predict import export

    export()
    import shutil

    shutil.copyfile(ROOT / "ranking" / "answer.csv", REPORTS / "ranking.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["graph", "als", "tower", "ranking", "all"], default="all"
    )
    parser.add_argument(
        "--cached", action="store_true", help="Use existing archive partitions"
    )
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    os.environ["I2I_CACHE"] = str(DATA)
    if not args.cached:
        prepare()
    exe = build()
    models = (
        ["graph", "als", "tower", "ranking"] if args.model == "all" else [args.model]
    )
    timings = []
    for name in models:
        start = time.perf_counter()
        if name == "ranking":
            train_ranking(exe)
        else:
            native(exe, name)
            if name == "tower":
                from tower import fit, predict

                predict(fit())
            else:
                native_results(name)
        timings.append([name, time.perf_counter() - start])
        pd.DataFrame(timings, columns=["model", "elapsed_seconds"]).to_csv(
            REPORTS / "timing.csv", index=False
        )
    if args.model == "all":
        from compare import compare

        compare()
        from report import chart, architecture

        architecture()
        chart()
    else:
        check(REPORTS / f"{args.model}.csv")


if __name__ == "__main__":
    main()
