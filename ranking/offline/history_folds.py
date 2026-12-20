"""Build earlier pools and their sequence features independently of the last fold."""

from concurrent.futures import ThreadPoolExecutor
from eda import ROOT, DATA
from fusion import tune, select, batches
import subprocess, sys, os


def compile_run(name, threads):
    source = ROOT.parent / "src" / "retrieval"
    program = "sequence.cpp" if "sequence" in name else "index.cpp"
    path = DATA / (name + (".exe" if sys.platform == "win32" else ""))
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            program,
            "-o",
            os.path.relpath(path, source),
        ],
        cwd=source,
        check=True,
    )

    def worker(i):
        subprocess.run([str(path), str(i), "4", name], cwd=DATA, check=True)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(worker, range(4)))
