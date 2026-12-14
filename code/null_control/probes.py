"""Loader of data/probes.json of the NULL target (written by target_null.py); same interface as
two_copy_experiment/probes.load()."""
import json
import numpy as np
from common import DANE


def load():
    d = json.load(open(DANE / "probes.json"))
    c = lambda L: np.array([x[0] + 1j * x[1] for x in L])
    for p in d["probes"].values():
        p["a"], p["b"] = c(p["a"]), c(p["b"])
        p["chi"] = {k: c(v) for k, v in p["chi"].items()}
    return d
