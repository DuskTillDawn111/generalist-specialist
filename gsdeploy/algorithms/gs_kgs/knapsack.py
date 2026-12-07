"""Finite-width, state-dependent multiple-choice knapsack from empty deployment."""

import time, math
from collections import Counter
import numpy as np
from .common import structure, identity


class Construct:
    def __init__(self, d, p):
        self.d, self.p = d, p
        self.count = np.asarray(p.count, float)
        self.N = float(sum(self.count))
        self.T = float(p.horizon)
        self.mu = np.maximum(p.mean, 1e-9)
        self.mem = np.array(
            [d.config["models"][m]["single_memory_mib"] for m in d.models]
        )
        self.cover = [
            sum(1 << q for q, t in enumerate(d.tasks) if (t, m) in d.edges)
            for m in d.models
        ]
        self.all = (1 << len(d.tasks)) - 1
        self.by_task = [
            [j for j, (tt, m) in enumerate(d.edges) if tt == t] for t in d.tasks
        ]
        self.mi = np.array([d.models.index(m) for t, m in d.edges])
        self.ti = np.array([d.tasks.index(t) for t, m in d.edges])
        # Original Task-cost template algebra, not inferred from old winners.
        self.taskcost = (
            1.60
            * p.p95
            / np.array([d.config["latency_reference_ms"][t] for t, m in d.edges])
            - p.quality
        )
        self.capacity_seconds = 0.0
        self.capacity_calls = 0

    def capacity(self, state, risk=None):
        st = time.perf_counter()
        risk = np.ones(len(self.d.tasks)) if risk is None else np.asarray(risk)
        remaining = np.array(state, float) * self.T
        alloc = np.zeros(len(self.d.edges))
        demand = self.count.copy()
        active = [[j for j in ids if state[self.mi[j]] > 0] for ids in self.by_task]
        order = sorted(
            range(len(active)),
            key=lambda q: (len(active[q]), -risk[q], self.d.tasks[q]),
        )
        for q in order:
            for j in sorted(
                active[q],
                key=lambda j: (self.taskcost[j], self.mu[j], self.d.models[self.mi[j]]),
            ):
                a = min(demand[q], max(0.0, remaining[self.mi[j]]) / self.mu[j])
                alloc[j] = a
                demand[q] -= a
                remaining[self.mi[j]] -= a * self.mu[j]
        ratios = demand / np.maximum(self.count, 1)
        P = float(alloc @ self.p.quality / self.N)
        service = float(alloc @ self.mu / self.N)
        gain = float(-alloc @ self.taskcost / self.N)
        self.capacity_calls += 1
        self.capacity_seconds += time.perf_counter() - st
        return dict(
            allocation=alloc,
            residual=demand,
            R=float(demand.sum() / self.N),
            Rmax=float(max(ratios)),
            bottleneck=int(np.argmax(ratios)),
            P=P,
            mean_service_ms=service,
            gain=gain,
            remaining_model_capacity_ms=remaining,
            task_order=order,
        )

    def rank(self, path):
        return (
            path["v"]["Rmax"],
            path["v"]["R"],
            -path["v"]["gain"],
            path["memory"],
            path["state"],
        )

    def group(self, path):
        return (path["coverage"], path["bucket"] // 16, path["v"]["bottleneck"])

    def insert(self, pool, path, K=3, B=128):
        """At most B stored paths, K per sparse DP key AT EVERY INSERTION."""
        key = (path["bucket"], path["replicas"], path["coverage"])
        bucket = pool.get(key, [])
        if any(p["state"] == path["state"] for p in bucket):
            return "duplicate"
        if len(bucket) >= K:
            worst = max(bucket, key=self.rank)
            if self.rank(path) >= self.rank(worst):
                return "state_K_prune"
            bucket.remove(worst)
        elif sum(map(len, pool.values())) >= B:
            groups = Counter(self.group(p) for b in pool.values() for p in b)
            newgroup = self.group(path)
            removable = [
                p for b in pool.values() for p in b if groups[self.group(p)] > 1
            ]
            worst = max(
                removable or [p for b in pool.values() for p in b], key=self.rank
            )
            if newgroup in groups and self.rank(path) >= self.rank(worst):
                return "global_width_prune"
            wk = (worst["bucket"], worst["replicas"], worst["coverage"])
            pool[wk].remove(worst)
            if not pool[wk]:
                del pool[wk]
        pool.setdefault(key, []).append(path)
        assert sum(map(len, pool.values())) <= B and all(
            len(b) <= K for b in pool.values()
        )
        return "retained"

    def orders(self):
        d = self.d

        def roleorder(gfirst):
            return sorted(
                range(len(d.models)),
                key=lambda m: (
                    int(
                        (d.config["models"][d.models[m]]["role"] == "generalist")
                        != gfirst
                    ),
                    float(
                        np.mean(
                            [
                                self.taskcost[j]
                                for j in range(len(d.edges))
                                if self.mi[j] == m
                            ]
                        )
                    ),
                    self.mem[m],
                    d.models[m],
                ),
            )

        return [roleorder(True), roleorder(False)]

    def build(self, risk=None):
        st = time.perf_counter()
        oldcalls = self.capacity_calls
        oldtime = self.capacity_seconds
        merged = {}
        logs = []
        total = 0
        for oi, order in enumerate(self.orders()):
            empty = tuple(0 for _ in self.d.models)
            initial = dict(
                state=empty,
                bucket=0,
                replicas=0,
                coverage=0,
                memory=0.0,
                v=self.capacity(empty, risk),
            )
            pool = {(0, 0, 0): [initial]}
            layers = []
            suffix = [0] * (len(order) + 1)
            for i in range(len(order) - 1, -1, -1):
                suffix[i] = suffix[i + 1] | self.cover[order[i]]
            for depth, mi in enumerate(order):
                nxt = {}
                counts = Counter()
                before = sum(map(len, pool.values()))
                for bucket in pool.values():
                    for path in bucket:
                        for n in (0, 1, 2, 3):
                            counts["extensions"] += 1
                            total += 1
                            mem = path["memory"] + n * self.mem[mi]
                            b = path["replicas"] + n
                            c = path["bucket"] + math.ceil(
                                n * self.mem[mi] / 256.0 - 1e-12
                            )
                            cov = path["coverage"] | (self.cover[mi] if n else 0)
                            if mem > 32768 + 1e-8 or b > 12 or c > 128:
                                counts["resource_prune"] += 1
                                continue
                            if cov | suffix[depth + 1] != self.all:
                                counts["safe_coverage_prune"] += 1
                                continue
                            state = list(path["state"])
                            state[mi] = n
                            state = tuple(state)
                            v = self.capacity(state, risk)
                            new = dict(
                                state=state,
                                bucket=c,
                                replicas=b,
                                coverage=cov,
                                memory=mem,
                                v=v,
                            )
                            reason = self.insert(nxt, new)
                            counts[reason] += 1
                pool = nxt
                live = sum(map(len, pool.values()))
                assert live <= 128 and counts["extensions"] <= 512
                layers.append(
                    dict(
                        depth=depth + 1,
                        model=self.d.models[mi],
                        previous_live=before,
                        live_paths=live,
                        dp_states=len(pool),
                        max_per_state=max(map(len, pool.values()), default=0),
                        counts=dict(counts),
                        retained=[
                            dict(
                                state=p["state"],
                                memory_G=p["memory"] / 1024,
                                bucket=p["bucket"],
                                replicas=p["replicas"],
                                coverage=p["coverage"],
                                residual=p["v"]["residual"].tolist(),
                                R=p["v"]["R"],
                                Rmax=p["v"]["Rmax"],
                                P=p["v"]["P"],
                                gain=p["v"]["gain"],
                                mean_service_ms=p["v"]["mean_service_ms"],
                            )
                            for bucket in pool.values()
                            for p in bucket
                        ],
                    )
                )
                if not pool:
                    break
            for bucket in pool.values():
                for path in bucket:
                    if path["coverage"] == self.all:
                        self.insert(merged, path, K=3, B=64)
            logs.append(
                dict(
                    order_index=oi,
                    model_order=[self.d.models[i] for i in order],
                    layers=layers,
                )
            )
        paths = sorted([p for b in merged.values() for p in b], key=self.rank)
        assert len(paths) <= 64
        return paths, dict(
            seconds=time.perf_counter() - st,
            capacity_seconds=self.capacity_seconds - oldtime,
            capacity_calls=self.capacity_calls - oldcalls,
            state_extensions=total,
            orders=logs,
            final_structures=len(paths),
            risk=None if risk is None else np.asarray(risk).tolist(),
            max_live_beam_paths=max(
                (l["live_paths"] for o in logs for l in o["layers"]), default=0
            ),
            max_paths_per_dp_state=max(
                (l["max_per_state"] for o in logs for l in o["layers"]), default=0
            ),
        )

    def route_seeds(self, state, risk=None):
        d = self.d
        rep = {m: int(n) for m, n in zip(d.models, state) if n}
        v = self.capacity(state, risk)
        seeds = []
        seen = set()
        for kind in ["replica", "capacity", "task_cost", "shared_capacity"]:
            routing = {}
            for q, t in enumerate(d.tasks):
                ids = [j for j in self.by_task[q] if state[self.mi[j]] > 0]
                ms = [d.models[self.mi[j]] for j in ids]
                if not ids:
                    raise ValueError("Uncovered completed structure")
                if kind == "replica":
                    w = np.array([state[self.mi[j]] for j in ids], float)
                elif kind == "capacity":
                    w = np.array(
                        [state[self.mi[j]] / max(1.0, self.mu[j]) for j in ids]
                    )
                elif kind == "task_cost":
                    w = np.eye(len(ids))[
                        min(
                            range(len(ids)),
                            key=lambda k: (self.taskcost[ids[k]], ms[k]),
                        )
                    ]
                else:
                    w = v["allocation"][ids].copy()
                    left = max(0.0, self.count[q] - sum(w))
                    k = min(
                        range(len(ids)), key=lambda k: (self.taskcost[ids[k]], ms[k])
                    )
                    w[k] += left
                if sum(w) <= 0:
                    raise ValueError("No route mass")
                routing[t] = dict(zip(ms, (w / sum(w)).tolist()))
            x = d.encode(dict(replicas=rep, routing=routing))
            key = identity(d, x)
            if key not in seen:
                seen.add(key)
                seeds.append((x, kind))
        return seeds


def risk_from_history(d, H):
    from .common import centers

    selected = centers(d, H)
    return (
        np.max(
            [
                [r["per_task"][t]["p95_ms"] / r["per_task"][t]["G2"] for t in d.tasks]
                for r in selected
            ],
            axis=0,
        )
        if selected
        else np.ones(len(d.tasks))
    )


def global_pool(d, p, constructor, H, rng, sampler, random=False):
    started = time.perf_counter()
    risk = risk_from_history(d, H)
    calls = []
    if random:
        states = {}
        attempts = 0
        for attempt in range(128):
            if len(states) >= 64:
                break
            x = sampler.sample(rng)
            c = d.decode(x)
            key = structure(d, c)
            states.setdefault(key, key)
            attempts += 1
        paths = [dict(state=s) for s in states]
        meta = dict(
            random_attempts=attempts,
            final_structures=len(paths),
            state_extensions=0,
            capacity_calls=0,
            capacity_seconds=0.0,
            orders=[],
            seconds=time.perf_counter() - started,
            risk=risk.tolist(),
            nonuniform=True,
        )
    else:
        paths, meta = constructor.build(risk)
    routing_st = time.perf_counter()
    routing_capacity_start = constructor.capacity_seconds
    routing_calls_start = constructor.capacity_calls
    pool = {}
    for path in paths:
        for x, kind in constructor.route_seeds(path["state"], risk):
            key = identity(d, x)
            pool.setdefault(
                key,
                dict(
                    vector=x,
                    candidate=d.decode(x),
                    source="global_random" if random else "global_knapsack",
                    route_template=kind,
                    parent_evaluation=None,
                    state=path["state"],
                ),
            )
            assert len(pool) <= 256
    meta["routing_seconds"] = time.perf_counter() - routing_st
    meta["routing_capacity_seconds_inclusive"] = (
        constructor.capacity_seconds - routing_capacity_start
    )
    st = time.perf_counter()
    if pool:
        values = list(pool.values())
        assert all(d.valid(v["vector"]) for v in values)
        costs = p.score(np.array([v["vector"] for v in values]))
        for v, cost in zip(values, costs):
            v["cost"] = float(cost)
    meta["routing_capacity_calls"] = constructor.capacity_calls - routing_calls_start
    meta["workprior_seconds"] = time.perf_counter() - st
    meta["workprior_calls"] = len(pool)
    meta["joint_candidates"] = len(pool)
    meta["total_seconds"] = time.perf_counter() - started
    meta["candidates"] = [
        {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in val.items()}
        | dict(identity=key)
        for key, val in pool.items()
    ]
    return pool, meta
