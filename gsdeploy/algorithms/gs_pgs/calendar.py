"""Equivalent implementation of the sealed four-iteration midpoint calendar.
No full predictor; no cross-decision result caches; no incremental approximation.
"""

from .common import *
import numpy as np
from bisect import bisect_right
from .light import Light as OriginalLight


def router_copy(router):
    # select mutates only credits/events/decision_seconds; update is never invoked here.
    out = copy(router)
    out.credits = deepcopy(router.credits)
    out.events = []
    out.decision_seconds = []
    out.updates = []
    return out


def reference_fast(state, raw):
    return router_copy(state.router).select(raw, dict(now_ms=raw["arrival_ms"]))


class IntervalIndex:
    """Per-replica sorted interval index; half-open [start,end).
 FIFO-disjoint intervals permit one predecessor query per other replica. An
 exact scan fallback handles any overlapping/degenerate calendar without a
 physical assumption. Query results follow original trace-index ordering.
 """

    def __init__(self, starts, ends, aliases, cats):
        self.starts = starts
        self.ends = ends
        self.aliases = aliases
        self.cats = cats
        self.groups = {}
        for j, a in enumerate(aliases):
            self.groups.setdefault(a, []).append(j)
        self.data = []
        for a, idx in self.groups.items():
            idx = sorted(idx, key=lambda j: (starts[j], j))
            ss = [float(starts[j]) for j in idx]
            disjoint = all(ends[x] <= starts[y] for x, y in zip(idx, idx[1:])) and all(
                ends[j] > starts[j] for j in idx
            )
            self.data.append((a, idx, ss, disjoint))

    def peers(self, probe, alias):
        found = []
        for a, idx, ss, disjoint in self.data:
            if a == alias:
                continue
            at = bisect_right(ss, probe)
            if disjoint:
                if at and self.ends[idx[at - 1]] > probe:
                    found.append(idx[at - 1])
            else:
                found.extend(j for j in idx[:at] if self.ends[j] > probe)
        found.sort()
        return [int(self.cats[j]) for j in found]


class FastLight(OriginalLight):
    def __init__(self, state, future):
        begin = time.perf_counter()
        self.state = state
        self.layout = state.layout
        self.future = future
        self.model = state.model
        self.now = state.now
        self.nprefix = len(state.trace)
        self.cats = state.cats
        self.rate_cache = {}
        self.calls = 0
        self.completed = {r["request_id"]: r for r in state.finished}
        self.active = {v["raw"]["request_id"]: v for v in state.active.values()}
        self.structure = structure(state.layout)
        self.reference_action = reference_fast(state, future[0])
        self.legal = tuple(state.layout.legal[future[0]["task"]])
        self.assign_cache = {}
        self.families = None
        self.seconds = time.perf_counter() - begin

    def assignment(self, action):
        if action in self.assign_cache:
            return self.assign_cache[action]
        start = time.perf_counter()
        if self.families is None:
            router = router_copy(self.state.router)
            self.families = [None] + [
                router.select(raw, dict(now_ms=raw["arrival_ms"]))
                for raw in self.future[1:]
            ]
            self.final_credits = router.credits
        rr = self.state.rr.copy()
        trace = list(self.state.trace)
        current = None
        for j, raw in enumerate(self.future):
            family = action if j == 0 else self.families[j]
            if family not in self.layout.legal[raw["task"]]:
                raise ValueError("Illegal family")
            aa = self.state.family_aliases[family]
            alias = aa[rr[family] % len(aa)]
            rr[family] += 1
            effective = max(self.now, raw["arrival_ms"])
            row = dict(raw, family=family, model=alias)
            if effective != raw["arrival_ms"]:
                row.update(
                    arrival_ms=effective,
                    original_arrival_ms=raw["arrival_ms"],
                    enqueue_ms=effective,
                )
            if j == 0:
                current = row
            trace.append(row)
        result = dict(
            trace=trace,
            current=current,
            credits=deepcopy(self.final_credits),
            rr=rr,
            seconds=time.perf_counter() - start,
        )
        self.assign_cache[action] = result
        return result

    def calendar(self, action, reference=None):
        self.calls += 1
        assign = self.assignment(action)
        trace = assign["trace"]
        n = len(trace)
        cats = np.array([self.cats[r["family"], r["task"]] for r in trace], np.int32)
        aliases = [r["model"] for r in trace]
        arr = np.array([r["arrival_ms"] for r in trace])
        native = np.array(
            [
                self.model["service"]["profiles"][
                    "|".join((r["family"], r["task"], r["profile_id"]))
                ]["native_ms"]
                for r in trace
            ]
        )
        starts = np.zeros(n)
        ends = np.zeros(n)
        variable = []
        seed_last = {a: -1e12 for a in self.state.aliases}
        for j, r in enumerate(trace):
            rid = r["request_id"]
            if rid in self.completed:
                starts[j] = self.completed[rid]["start_ms"]
                ends[j] = self.completed[rid]["end_ms"]
            elif rid in self.active:
                a = self.active[rid]
                starts[j] = a["start"]
                ends[j] = self.now + a["remaining"] / self.rate(
                    cats[j], [], a["high_overlap"]
                )
                variable.append(j)
            else:
                starts[j] = max(self.now, arr[j], seed_last[aliases[j]])
                ends[j] = starts[j] + native[j]
                variable.append(j)
            seed_last[aliases[j]] = ends[j]
        # Every replica belongs to its actual supported task set. There is no task-specific rule.
        # Only unfinished records are updated; completed history and its energy events are immutable.
        for iteration in range(4):
            old_starts, old_ends = starts.copy(), ends.copy()
            last = {a: -1e12 for a in self.state.aliases}
            index = IntervalIndex(old_starts, old_ends, aliases, cats)
            for j, r in enumerate(trace):
                rid = r["request_id"]
                alias = aliases[j]
                c = int(cats[j])
                if rid in self.completed:
                    last[alias] = ends[j]
                    continue
                if rid in self.active:
                    a = self.active[rid]
                    st = a["start"]
                    left = self.now
                    work = a["remaining"]
                    high = a["high_overlap"]
                else:
                    st = max(self.now, arr[j], last[alias])
                    left = st
                    gap = max(0.0, st - last[alias])
                    work = native[j] * (
                        1
                        + self.model["idle_gap_service"]["alpha"][c]
                        * (
                            -math.expm1(
                                -gap / self.model["idle_gap_service"]["tau_ms"][c]
                            )
                        )
                    )
                    high = False
                probe = max(
                    left, (max(left, old_starts[j]) + max(left, old_ends[j])) * 0.5
                )
                peers = index.peers(probe, alias)
                en = left + work / self.rate(c, peers, high)
                starts[j] = st
                ends[j] = en
                last[alias] = en
        score = self.score(trace, starts, ends, cats)
        affected = []
        if reference is not None:
            affected = [
                j
                for j in variable
                if trace[j]["family"] != reference["trace"][j]["family"]
                or trace[j]["model"] != reference["trace"][j]["model"]
                or abs(starts[j] - reference["starts"][j]) > 1e-9
                or abs(ends[j] - reference["ends"][j]) > 1e-9
            ]
        return dict(
            trace=trace,
            starts=starts,
            ends=ends,
            categories=cats,
            score=score,
            assignment=assign,
            affected_indices=affected,
        )

    def direct(self, action, ref):
        # Estimate only current request; all other quality/latency/energy events stay at reference.
        j = self.nprefix
        assignment = self.assignment(action)
        r = assignment["current"]
        a = r["model"]
        c = self.cats[r["family"], r["task"]]
        before = [k for k in range(j) if ref["trace"][k]["model"] == a]
        prev = max((ref["ends"][k] for k in before), default=-1e12)
        st = max(self.now, r["arrival_ms"], prev)
        gap = max(0.0, st - prev)
        native = self.model["service"]["profiles"][
            "|".join((r["family"], r["task"], r["profile_id"]))
        ]["native_ms"]
        peers = [
            int(ref["categories"][k])
            for k in range(len(ref["trace"]))
            if k != j
            and ref["trace"][k]["model"] != a
            and ref["starts"][k] <= st < ref["ends"][k]
        ]
        service = (
            native
            * (
                1
                + self.model["idle_gap_service"]["alpha"][c]
                * (-math.expm1(-gap / self.model["idle_gap_service"]["tau_ms"][c]))
            )
            / self.rate(c, peers)
        )
        trace = list(ref["trace"])
        trace[j] = r
        starts = ref["starts"].copy()
        ends = ref["ends"].copy()
        cats = ref["categories"].copy()
        starts[j] = st
        ends[j] = st + service
        cats[j] = c
        v = self.score(trace, starts, ends, cats)
        return dict(
            U=v["U"] - ref["score"]["U"],
            quality=v["AP"] - ref["score"]["AP"],
            latency=-1.6 * (v["AD"] - ref["score"]["AD"]),
            energy=-0.05 * (v["energy_j"] - ref["score"]["energy_j"]) / 7466888.7,
            response_ms=st + service - r.get("original_arrival_ms", r["arrival_ms"]),
            queue_ms=st - r.get("original_arrival_ms", r["arrival_ms"]),
            service_ms=service,
            incremental_energy_j=v["energy_j"] - ref["score"]["energy_j"],
        )
