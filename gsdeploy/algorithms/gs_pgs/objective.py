"""Read-only 60-cohort aggregation of a single unchanged G1 calendar.
No calendar/physical continuation in this module; end score stays frozen.
"""

from .common import *
import numpy as np
from tools.unified_ocr_quality_20261203.science import quality
from tools.predictor_stability_20261202.power_events import energy
from .retained import RetainedLight, choose as frozen_choose


def aggregate(layout, cal, public=None):
    trace = cal["trace"]
    starts = np.asarray(cal["starts"])
    ends = np.asarray(cal["ends"])
    catmap = {tuple(v): i for i, v in enumerate(layout.model["service"]["categories"])}
    cats = np.asarray(
        cal.get("categories", [catmap[r["family"], r["task"]] for r in trace]), np.int32
    )
    arr = np.array([r.get("original_arrival_ms", r["arrival_ms"]) for r in trace])
    assert np.all(arr[1:] >= arr[:-1])
    mem = layout.validate() / 32768
    horizon = max(3600000.0, float(max(ends)))
    points = []
    if public is not None:
        now = public["time_ms"]
        done = {r["request_id"]: r for r in public["completed"]}
        active = public["active"]
        for j, r in enumerate(trace):
            if r["request_id"] in done:
                d = done[r["request_id"]]
                assert starts[j] == d["start_ms"] and ends[j] == d["end_ms"]
        # All starts before now belong to real completed or currently active jobs.
        active_ids = {v["raw"]["request_id"] for v in active.values()}
        assert all(
            r["request_id"] in done or r["request_id"] in active_ids
            for j, r in enumerate(trace)
            if starts[j] < now
        )
        keep = starts < now
        hist = float(
            energy(
                layout.model["stateful_power"],
                starts[keep],
                np.minimum(ends[keep], now),
                cats[keep],
                now,
            )
        )
        assert abs(hist - public["energy_j"]) <= 1e-6, (
            "Actual energy prefix mismatch",
            hist,
            public["energy_j"],
        )
    for minute in range(1, 61):
        tick = minute * 60000.0
        n = int(np.searchsorted(arr, tick, side="right"))
        P = quality(trace[:n], layout.config["quality_anchors"])["P"] if n else 0.0
        AD = 0.0
        per = {}
        for t in layout.tasks:
            idx = [j for j, r in enumerate(trace[:n]) if r["task"] == t]
            p = float(np.quantile(ends[idx] - arr[idx], 0.95)) if idx else 0.0
            part = len(idx) / 42778 * p / layout.references[t]["S2"]
            AD += part
            per[t] = dict(N=len(idx), p95_ms=p, latency_penalty=1.6 * part)
        end = horizon if minute == 60 else tick
        keep = starts < end
        J = float(
            energy(
                layout.model["stateful_power"],
                starts[keep],
                np.minimum(ends[keep], end),
                cats[keep],
                end,
            )
        )
        AP = n / 42778 * P
        E = J / 7466888.7
        M = mem * minute / 60
        points.append(
            dict(
                minute=minute,
                U=AP - 1.6 * AD - 0.05 * E - 0.06 * M,
                AP=AP,
                AD=AD,
                E=E,
                M=M,
                N=n,
                per_task=per,
            )
        )
    assert abs(points[-1]["U"] - cal["score"]["U"]) <= EPS
    return points


def from_scores(legal, old, endpoint, pathmean, weight):
    if weight == 0.0:
        scores = {m: endpoint[m] - endpoint[old] for m in legal}
    else:
        scores = {
            m: (1 - weight) * (endpoint[m] - endpoint[old])
            + weight * (pathmean[m] - pathmean[old])
            for m in legal
        }
    best = max(scores.values())
    selected = (
        old
        if scores[old] >= best - EPS
        else max(legal, key=lambda m: (scores[m], -list(legal).index(m)))
    )
    return selected, scores


def choose(state, future, plan, weight):
    assert weight in [0.0, 0.1, 0.25]
    if weight == 0.0:
        return frozen_choose(state, future, plan)
    legal = state.layout.legal[future[0]["task"]]
    if len(legal) == 1:
        return dict(
            selected=legal[0],
            scores={legal[0]: 0.0},
            direct={},
            external={},
            full_calls=0,
            light_calls=0,
            singleton=True,
            path_aggregation_ms=0.0,
        )
    light = RetainedLight(state, future, plan)
    d = light.decide(externality=True, details=True)
    t = time.perf_counter()
    # Reading the live public state is part of actual candidate computation cost.
    public = state.public()
    pp = {m: aggregate(state.layout, cal, public) for m, cal in d["calendars"].items()}
    endpoint = {m: c["score"]["U"] for m, c in d["calendars"].items()}
    means = {m: sum(x["U"] for x in p) / 60 for m, p in pp.items()}
    selected, scores = from_scores(
        legal, plan[len(state.trace)], endpoint, means, weight
    )
    d.update(
        selected=selected,
        endpoint_scores=d["scores"],
        scores=scores,
        path_means=means,
        path_points=pp,
        path_aggregation_ms=(time.perf_counter() - t) * 1000,
        weight=weight,
    )
    # Existing direct/external terms retained unchanged as diagnostics. The sole
    # algorithm change is the declared final candidate selection objective.
    d["reference"] = None
    d["calendars"] = {}
    return d
