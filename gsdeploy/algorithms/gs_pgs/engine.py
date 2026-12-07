"""Exact saved-calendar aggregation. Never invokes a calendar or predictor.

The frozen analytic power integrator is reused unchanged. Caches are scoped to
one workload's immutable metadata or one explicitly supplied decision pair.
"""

import numpy as np
from bisect import insort
from tools.predictor_stability_20261202.power_events import energy
from tools.predictor_stability_20261202.power_clock import integrate

EPS = 1e-10


class Static:
    def __init__(self, layout, trace, H=60):
        self.layout = layout
        self.H = H
        self.ticks = np.arange(1, H + 1, dtype=float) * (3600000.0 / H)
        self.arr = np.asarray(
            [r.get("original_arrival_ms", r["arrival_ms"]) for r in trace]
        )
        assert np.all(np.diff(self.arr) >= 0)
        self.ids = tuple(r["request_id"] for r in trace)
        self.task_names = tuple(layout.tasks)
        self.task = np.asarray(
            [self.task_names.index(r["task"]) for r in trace], np.int32
        )
        self.qorder = tuple(dict.fromkeys(self.task.tolist()))
        self.n = np.searchsorted(self.arr, self.ticks, side="right")
        self.indices = [
            np.flatnonzero(self.task == k) for k in range(len(self.task_names))
        ]
        self.counts = np.column_stack(
            [np.searchsorted(idx, self.n, side="left") for idx in self.indices]
        )
        self.s2 = np.asarray([layout.references[t]["S2"] for t in self.task_names])
        self.mem = layout.validate() / 32768
        assert 0 <= self.mem <= 1
        self.M = self.mem * np.arange(1, H + 1) / H
        self.catmap = {
            tuple(v): i for i, v in enumerate(layout.model["service"]["categories"])
        }
        self.families = tuple(
            dict.fromkeys(m for t in self.task_names for m in layout.legal[t])
        )
        self.fmap = {m: i for i, m in enumerate(self.families)}
        stats = layout.config["_c3r_q1_stats"]
        self.errors = np.zeros((len(self.task_names), len(self.families)))
        self.units = np.zeros_like(self.errors)
        for k, t in enumerate(self.task_names):
            for m in layout.legal[t]:
                self.errors[k, self.fmap[m]] = stats[t][m]["errors"]
                self.units[k, self.fmap[m]] = stats[t][m]["units"]
        self.anchors = np.array(
            [layout.config["quality_anchors"][t] for t in self.task_names]
        )
        for value in self.__dict__.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
        for a in self.indices:
            a.flags.writeable = False

    def check_trace(self, trace):
        assert len(trace) == len(self.arr)
        assert all(
            r["request_id"] == rid
            and r["task"] == self.task_names[k]
            and r.get("original_arrival_ms", r["arrival_ms"]) == at
            for r, rid, k, at in zip(trace, self.ids, self.task, self.arr)
        )


def family_counts(st, codes):
    # Integer sufficient statistics retain the original error/units ratio.
    out = np.zeros((st.H, len(st.task_names), len(st.families)), dtype=np.int64)
    for k, idx in enumerate(st.indices):
        for f in range(len(st.families)):
            prefix = np.r_[0, np.cumsum(codes[idx] == f)]
            out[:, k, f] = prefix[st.counts[:, k]]
    return out


def quality_prefix(st, counts):
    P = np.zeros(st.H)
    for k in st.qorder:
        # Same nonlinear Q1 aggregate as original, NOT mean per-request quality.
        err = sum(counts[:, k, f] * st.errors[k, f] for f in range(len(st.families)))
        units = sum(counts[:, k, f] * st.units[k, f] for f in range(len(st.families)))
        raw = np.zeros(st.H)
        np.divide(err, units, out=raw, where=units != 0)
        lo, hi = st.anchors[k]
        norm = (1 - raw - lo) / (hi - lo)
        fraction = np.zeros(st.H)
        np.divide(st.counts[:, k], st.n, out=fraction, where=st.n != 0)
        P += fraction * norm
    return st.n / 42778 * P


def lerp(a, b, g):
    # NumPy _lerp switches subtraction endpoint at .5 for numerical stability.
    d = b - a
    return b - d * (1 - g) if g >= 0.5 else a + d * g


def percentiles(st, response, method):
    values = np.zeros((st.H, len(st.task_names)))
    lower = np.zeros_like(values)
    upper = np.zeros_like(values)
    for k, idx in enumerate(st.indices):
        r = response[idx]
        ns = st.counts[:, k]
        if method in ("numpy", "quantile"):
            for h, n in enumerate(ns):
                if n == 0:
                    continue
                rank = 0.95 * (int(n) - 1)
                lo = int(rank)
                hi = int(np.ceil(rank))
                g = rank - lo
                if method == "quantile":
                    values[h, k] = float(np.quantile(r[:n], 0.95))
                    v = np.partition(r[:n], (lo, hi))
                    a, b = v[lo], v[hi]
                else:
                    v = np.partition(r[:n], (lo, hi))
                    a, b = v[lo], v[hi]
                    values[h, k] = lerp(a, b, g)
                lower[h, k] = a
                upper[h, k] = b
        elif method == "bisect":
            ordered = []
            previous = 0
            for h, n in enumerate(ns):
                for x in r[previous:n]:
                    insort(ordered, float(x))
                previous = n
                if n == 0:
                    continue
                rank = 0.95 * (int(n) - 1)
                lo = int(rank)
                hi = int(np.ceil(rank))
                g = rank - lo
                a, b = ordered[lo], ordered[hi]
                lower[h, k] = a
                upper[h, k] = b
                values[h, k] = lerp(a, b, g)
        elif method == "fenwick":
            coordinates = np.unique(r)
            ranks = np.searchsorted(coordinates, r) + 1
            tree = [0] * (len(coordinates) + 1)
            previous = 0

            def kth(target):
                pos = 0
                step = (
                    1 << (len(coordinates).bit_length() - 1) if len(coordinates) else 0
                )
                while step:
                    nxt = pos + step
                    if nxt < len(tree) and tree[nxt] < target:
                        pos = nxt
                        target -= tree[nxt]
                    step >>= 1
                return coordinates[pos]

            for h, n in enumerate(ns):
                for position in ranks[previous:n]:
                    j = int(position)
                    while j < len(tree):
                        tree[j] += 1
                        j += j & -j
                previous = n
                if n == 0:
                    continue
                rank = 0.95 * (int(n) - 1)
                lo = int(rank)
                hi = int(np.ceil(rank))
                g = rank - lo
                a, b = kth(lo + 1), kth(hi + 1)
                lower[h, k] = a
                upper[h, k] = b
                values[h, k] = lerp(a, b, g)
        else:
            raise ValueError(method)
    return values, lower, upper


def energy_scan(parameters, starts, ends, cats, checkpoints):
    """One sorted event/count scan, using unmodified frozen power integration.

    Extra checkpoint boundaries only split the same analytic intervals. Event
    grouping retains half-open activity; no model/equation/coefficients changed.
    """
    checkpoints = np.asarray(checkpoints, float)
    horizon = float(max(checkpoints, default=0.0))
    assert np.all(starts >= 0) and np.all(ends >= starts)
    keep = starts < horizon
    a = starts[keep]
    b = np.minimum(ends[keep], horizon)
    c = cats[keep]
    times = np.unique(np.r_[0.0, a, b, checkpoints])
    C = len(parameters["coefficients"])
    changes = np.zeros((len(times), C), dtype=np.int64)
    np.add.at(changes, (np.searchsorted(times, a), c), 1)
    np.add.at(changes, (np.searchsorted(times, b), c), -1)
    counts = np.cumsum(changes, axis=0)[:-1]
    # Uses the exact frozen integrate_clock C++ dependency, not a new power model.
    parts, _ = integrate(np.diff(times) / 1000.0, counts, parameters)
    prefix = np.r_[0.0, np.cumsum(parts)]
    return prefix[np.searchsorted(times, checkpoints)]


class PairContext:
    """Only one decision's public history, discarded after pair evaluation."""

    def __init__(self, st, public):
        self.st = st
        self.public = public
        self.done = (
            {} if public is None else {r["request_id"]: r for r in public["completed"]}
        )
        self.active = (
            set()
            if public is None
            else {v["raw"]["request_id"] for v in public["active"].values()}
        )
        self.base_codes = None
        self.base_counts = None
        self.history_signature = None

    def check(self, trace, starts, ends, cats):
        if self.public is None:
            return
        now = self.public["time_ms"]
        for j, r in enumerate(trace):
            rid = r["request_id"]
            if rid in self.done:
                row = self.done[rid]
                assert starts[j] == row["start_ms"] and ends[j] == row["end_ms"]
            if starts[j] < now:
                assert rid in self.done or rid in self.active
        keep = starts < now
        signature = (
            starts[keep].tobytes(),
            np.minimum(ends[keep], now).tobytes(),
            cats[keep].tobytes(),
        )
        if self.history_signature is None:
            self.history_signature = signature
        else:
            assert (
                signature == self.history_signature
            ), "Candidate changed actual historical power intervals"

    def quality(self, codes):
        if self.base_codes is None:
            counts = family_counts(self.st, codes)
            self.base_codes = codes.copy()
            self.base_counts = counts
            return quality_prefix(self.st, counts)
        counts = self.base_counts.copy()
        for j in np.flatnonzero(codes != self.base_codes):
            take = self.st.n > j
            k = self.st.task[j]
            counts[take, k, self.base_codes[j]] -= 1
            counts[take, k, codes[j]] += 1
        return quality_prefix(self.st, counts)


def candidate(st, cal, public=None, p95="bisect", scan=True, context=None):
    trace = cal["trace"]
    st.check_trace(trace)
    starts = np.asarray(cal["starts"], float)
    ends = np.asarray(cal["ends"], float)
    assert (
        starts.shape == ends.shape == st.arr.shape
        and np.isfinite(starts).all()
        and np.isfinite(ends).all()
    )
    cats = np.asarray(
        cal.get("categories", [st.catmap[r["family"], r["task"]] for r in trace]),
        np.int32,
    )
    codes = np.asarray([st.fmap[r["family"]] for r in trace], np.int32)
    ctx = PairContext(st, public) if context is None else context
    ctx.check(trace, starts, ends, cats)
    AP = (
        ctx.quality(codes)
        if context is not None
        else quality_prefix(st, family_counts(st, codes))
    )
    pv, lower, upper = percentiles(st, ends - st.arr, p95)
    AD = np.zeros(st.H)
    for k in range(len(st.task_names)):
        AD += st.counts[:, k] / 42778 * pv[:, k] / st.s2[k]
    checkpoints = st.ticks.copy()
    checkpoints[-1] = max(3600000.0, float(max(ends, default=0.0)))
    params = st.layout.model["stateful_power"]
    if scan:
        query = (
            checkpoints
            if public is None
            else np.r_[checkpoints, float(public["time_ms"])]
        )
        result = energy_scan(params, starts, ends, cats, query)
        joules = result[: st.H]
        if public is not None:
            assert abs(result[-1] - public["energy_j"]) <= 1e-6
    else:
        if public is not None:
            now = public["time_ms"]
            keep = starts < now
            hist = energy(
                params, starts[keep], np.minimum(ends[keep], now), cats[keep], now
            )
            assert abs(hist - public["energy_j"]) <= 1e-6
        joules = np.asarray(
            [
                energy(
                    params,
                    starts[starts < t],
                    np.minimum(ends[starts < t], t),
                    cats[starts < t],
                    t,
                )
                for t in checkpoints
            ]
        )
    E = joules / 7466888.7
    U = AP - 1.6 * AD - 0.05 * E - 0.06 * st.M
    assert abs(U[-1] - cal["score"]["U"]) <= EPS
    points = [
        dict(
            minute=(h + 1) * 60 / st.H,
            U=float(U[h]),
            AP=float(AP[h]),
            AD=float(AD[h]),
            E=float(E[h]),
            M=float(st.M[h]),
            N=int(st.n[h]),
            per_task={
                t: dict(
                    N=int(st.counts[h, k]),
                    p95_ms=float(pv[h, k]),
                    latency_penalty=float(
                        1.6 * (st.counts[h, k] / 42778 * pv[h, k] / st.s2[k])
                    ),
                )
                for k, t in enumerate(st.task_names)
            },
        )
        for h in range(st.H)
    ]
    return points, dict(p95=pv, lower=lower, upper=upper, joules=joules)


def pair(st, pair_input, p95="bisect", scan=True, shared=True):
    # Required pair adaptation, cache creation/update, both candidate outputs and
    # original float score ordering all live inside this timed callable.
    from path_objective import from_scores

    context = PairContext(st, pair_input["public"]) if shared else None
    points = {}
    diagnostics = {}
    for m, c in pair_input["cals"].items():
        points[m], diagnostics[m] = candidate(
            st, c, pair_input["public"], p95, scan, context
        )
    endpoint = {m: c["score"]["U"] for m, c in pair_input["cals"].items()}
    means = {m: sum(v["U"] for v in pp) / 60 for m, pp in points.items()}
    chosen, scores = from_scores(
        pair_input["legal"], pair_input["old"], endpoint, means, 0.1
    )
    return dict(points=points, chosen=chosen, scores=scores, diagnostics=diagnostics)
