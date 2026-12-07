from tools.gs_pwas_20261203.common import ROOT, read, write, sha
from .domain import Domain
import numpy as np
import json, hashlib

OUT = ROOT / "experiments/pwas-ne-gs-guidance-20261203"
OLD = ROOT / "experiments/pwas-non-enumerative-20261203"
SEEDS = [26120311, 26120312, 26120313]
METHODS = ["PWAS-NE-R", "PWAS-NE-P", "PWAS-NE-F", "PWAS-NE-PF"]
SCENES = ["H1", "H2"]
STEPS = (0.04, 0.08, 0.10, 0.16, 0.20, 0.25, 0.40, 0.50, 0.60, 0.80, 1.0)


def identity(d, x):
    return candidate_identity(d, d.decode(x))


def candidate_identity(d, c):
    data = [
        tuple(c["replicas"].get(m, 0) for m in d.models),
        tuple(round(c["routing"][t].get(m, 0), 10) for t, m in d.edges),
    ]
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def label(r):
    return max(r["Vmax"] - 1.0, 1.0 if r["unused_replicas"] else -1.0)


def rank(r):
    return (max(0.0, r["Vmax"] - 1.0), len(r["unused_replicas"]), -r["U"])


class Meter:
    def __init__(self):
        self.times = {}

    def add(self, key, value):
        self.times[key] = self.times.get(key, 0.0) + value


def prior(d, scene):
    from tools.unified_predictor_20261202.registry import load
    from .quality import Quality
    from .workprior import WorkPrior

    return WorkPrior(d, load()[0], scene, Quality(d, scene), "Full", Meter())
