"""Fast inference using packaged weights. No validation labels required."""

from pathlib import Path
import argparse, shutil, os
from common import DATA, ROOT, REPORTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["graph", "als", "tower", "ranking"], default="ranking"
    )
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Reuse the prepared cache for this archive",
    )
    args = parser.parse_args()
    os.environ["I2I_CACHE"] = str(DATA)
    REPORTS.mkdir(exist_ok=True)
    if args.model == "ranking":
        from ranking.src.prepare import prepare
        from ranking.src.predict import export

        if not args.cached:
            prepare()
        export()
        shutil.copyfile(ROOT / "ranking" / "answer.csv", ROOT / "answer.csv")
        return
    from train import prepare, build, native
    from common import native_results, MODELS
    from ranking.src.verify import check

    if not args.cached:
        prepare()
    native(build(), args.model)
    if args.model == "tower":
        import torch
        from tower import TwoTower, predict

        net = TwoTower()
        net.load_state_dict(
            torch.load(MODELS / "two_tower.pt", map_location="cpu", weights_only=True)
        )
        predict(net)
    else:
        native_results(args.model)
    check(REPORTS / f"{args.model}.csv")


if __name__ == "__main__":
    main()
