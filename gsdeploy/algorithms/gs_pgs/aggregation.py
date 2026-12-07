"""Production-shaped pure aggregation API; no scheduling or physics calls.

Static initialization is explicit. Each call creates and discards decision data.
The measured Shared ablation was slower overall, so Fast uses Energy+Bisect.
"""

import time
import numpy as np
from .engine import Static, pair
from .objective import from_scores, aggregate as reference_aggregate


def safe_selection(legal, old, endpoint, means, recompute):
    chosen, scores = from_scores(legal, old, endpoint, means, 0.1)
    bound = (
        64
        * np.finfo(float).eps
        * (
            1
            + sum(abs(v) for v in endpoint.values())
            + sum(abs(v) for v in means.values())
        )
    )
    ambiguous = any(abs(scores[m] - 1e-10) <= bound for m in legal if m != old)
    elapsed = 0.0
    reference_points = None
    if ambiguous:
        start = time.perf_counter()
        reference_points, reference_means = recompute()
        chosen, scores = from_scores(legal, old, endpoint, reference_means, 0.1)
        elapsed = (time.perf_counter() - start) * 1000
    return chosen, scores, ambiguous, elapsed, reference_points


class FastAggregator:
    def __init__(self, layout, workload_trace):
        self.static = Static(layout, workload_trace)

    def __call__(self, cals, public, legal, old):
        value = pair(
            self.static,
            dict(cals=cals, public=public, legal=legal, old=old),
            p95="bisect",
            scan=True,
            shared=False,
        )
        endpoint = {m: c["score"]["U"] for m, c in cals.items()}
        means = {m: sum(v["U"] for v in pp) / 60 for m, pp in value["points"].items()}

        def recompute():
            pp = {
                m: reference_aggregate(self.static.layout, c, public)
                for m, c in cals.items()
            }
            return pp, {m: sum(x["U"] for x in rows) / 60 for m, rows in pp.items()}

        chosen, scores, fallback, ms, points = safe_selection(
            legal, old, endpoint, means, recompute
        )
        if points is not None:
            value["points"] = points
        value.update(
            chosen=chosen,
            scores=scores,
            numeric_fallback=fallback,
            numeric_fallback_ms=ms,
        )
        return value
