from .support import (
    ROOT,
    read,
    write,
    sha,
    Domain,
    identity,
    candidate_identity,
    prior,
    STEPS,
)
import numpy as np

OLD = ROOT / "experiments/gs-knapsack-global-search-20261203"
OUT = ROOT / "experiments/gs-kgs-selection-diversity-20261203"
NE = ROOT / "experiments/pwas-non-enumerative-20261203"
GUIDE = ROOT / "experiments/pwas-ne-gs-guidance-20261203"
SCENES = ["H1", "H2"]
SEEDS = [26120311, 26120312, 26120313]
METHODS = ["GS-KGS-S", "GS-KGS-SD"]


def structure(d, c):
    return tuple(c["replicas"].get(m, 0) for m in d.models)


def centers(d, H):
    # Exact formal qualification cost ordering, with stable history tie-break.
    out = []
    seen = set()
    for r in sorted(H, key=lambda r: r.get("qualification_cost", r["f"])):
        state = structure(d, r["candidate"])
        if state in seen:
            continue
        seen.add(state)
        out.append(r)
        if len(out) == 3:
            break
    return out
