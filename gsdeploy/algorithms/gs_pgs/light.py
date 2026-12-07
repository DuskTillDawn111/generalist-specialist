"""Full-suffix approximate FIFO calendars. Never imports a full v6 evaluator.
Four deterministic midpoint-occupancy iterations; frozen rate/gap and power laws.
These calendars are scoring proxies, never scientific execution ground truth.
"""

from .common import *
import numpy as np
from .routing import assignments, reference_action
from tools.task_diversity_mms_20261117.predictor import correction_features
from tools.replica3_concurrency_20261125.predictor import pair_log_rate
from tools.predictor_stability_20261202.power_events import energy
from tools.unified_ocr_quality_20261203.science import quality


class Light:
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
        self.reference_action = reference_action(state, future[0])
        self.legal = tuple(state.layout.legal[future[0]["task"]])
        self.seconds = time.perf_counter() - begin

    def rate(self, c, peers, high=False):
        high = bool(
            high
            or len(peers) + 1 >= self.model["high_overlap_correction"]["minimum_active"]
        )
        key = (c, tuple(sorted(peers)), high)
        if key not in self.rate_cache:
            pp = [dict(cat=p) for p in peers]
            x = correction_features(
                c,
                pp,
                self.model["service"]["categories"],
                high,
                len(self.state.aliases),
                self.state.tasks,
            )
            v = float(
                x @ np.asarray(self.model["integrated_correction"]["theta"])
            ) + pair_log_rate(self.model, c, pp)
            if len(peers) + 1 == 12:
                v += self.model.get("twelve_active_log_rate", 0.0)
            self.rate_cache[key] = (
                math.exp(float(np.clip(v, -2, 2))) / self.model["baseline_factors"][c]
            )
        return self.rate_cache[key]

    def score(self, trace, starts, ends, categories):
        n = len(trace)
        P = quality(trace, self.layout.config["quality_anchors"])["P"]
        D = 0.0
        per = {}
        for t in self.layout.tasks:
            idx = [j for j, r in enumerate(trace) if r["task"] == t]
            response = [
                ends[j] - trace[j].get("original_arrival_ms", trace[j]["arrival_ms"])
                for j in idx
            ]
            p = float(np.quantile(response, 0.95)) if idx else 0.0
            D += len(idx) / n * p / self.layout.references[t]["S2"]
            per[t] = p
        horizon = max(3600000.0, max(ends))
        joules = float(
            energy(self.model["stateful_power"], starts, ends, categories, horizon)
        )
        return dict(
            U=n / 42778 * P
            - 1.6 * n / 42778 * D
            - 0.05 * joules / 7466888.7
            - 0.06 * self.layout.validate() / 32768,
            P=P,
            D=D,
            AP=n / 42778 * P,
            AD=n / 42778 * D,
            energy_j=joules,
            per_task=per,
            end_ms=horizon,
        )

    def calendar(self, action, reference=None):
        self.calls += 1
        assign = assignments(self.state, self.future, action)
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
                peers = [
                    int(cats[k])
                    for k in np.flatnonzero((old_starts <= probe) & (old_ends > probe))
                    if aliases[k] != alias
                ]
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
        assignment = assignments(self.state, self.future, action)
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

    def decide(self, externality=False, details=True):
        begin = time.perf_counter()
        ref = self.calendar(self.reference_action)
        prep = time.perf_counter() - begin
        direct = {}
        scores = {}
        external = {}
        calendars = {}
        extseconds = 0.0
        direct = {action: self.direct(action, ref) for action in self.legal}
        base = direct[self.reference_action].copy()
        for action in self.legal:
            for key in ["U", "quality", "latency", "energy", "incremental_energy_j"]:
                direct[action][key] -= base[key]
            if externality:
                t = time.perf_counter()
                cal = (
                    ref
                    if action == self.reference_action
                    else self.calendar(action, ref)
                )
                system = cal["score"]["U"] - ref["score"]["U"]
                external[action] = system - direct[action]["U"]
                scores[action] = direct[action]["U"] + external[action]
                assert abs(scores[action] - system) < 1e-14
                extseconds += time.perf_counter() - t
                if details:
                    calendars[action] = cal
            else:
                external[action] = 0.0
                scores[action] = direct[action]["U"]
        selected = max(
            self.legal,
            key=lambda m: (scores[m], m == self.reference_action, -self.legal.index(m)),
        )
        return dict(
            selected=selected,
            scores=scores,
            direct=direct,
            external=external,
            reference_action=self.reference_action,
            reference=ref if details else None,
            calendars=calendars,
            light_calls=self.calls,
            full_calls=0,
            seconds=time.perf_counter() - begin + self.seconds,
            reference_calendar_seconds=prep,
            preparation_seconds=self.seconds,
            externality_seconds=extseconds,
        )
