from eda import ROOT
import json


def chosen():
    return json.loads((ROOT / "winner.json").read_text())
