"""Bounded on-demand GS operations. Never calls full physical prediction."""

import time, copy
from collections import Counter, OrderedDict
import numpy as np
from .common import identity, STEPS, candidate_identity, centers
from .exchange import cover_dp


class Physics:
    def __init__(self, d, p):
        self.d, self.p = d, p
        self.cache = OrderedDict()
        self.total_calls = 0
        self.total_seconds = 0.0
        self.g2 = np.array(
            [
                __import__(
                    "tools.gs_pwas_20261203.common", fromlist=["engine"]
                ).engine.references(len(d.tasks))[t]["G2"]
                for t in d.tasks
            ]
        )

    def unchecked(self, c):
        # Used ONLY by low-cost scoring for over-resource candidates. Routing,
        # states and coverage remain checked; cannot pass this vector to v6.
        d = self.d
        x = np.r_[-np.ones(d.nc), np.zeros(d.d - d.nc)]
        for m in d.models:
            x[d.blocks[m][c["replicas"].get(m, 0)]] = 1
        for i, (t, m) in enumerate(d.edges):
            x[i] = 2 * c["routing"][t].get(m, 0) - 1
        return x

    def repair(self, reps, routing, mode="inherit"):
        d = self.d
        reps = {m: int(n) for m, n in reps.items() if n}
        rr = {}
        for t in d.tasks:
            active = [m for m in reps if (t, m) in d.edges]
            if not active:
                return None
            vals = []
            for m in active:
                j = d.edges.index((t, m))
                n = reps[m]
                val = (
                    routing.get(t, {}).get(m, 0)
                    if mode == "inherit"
                    else (
                        n
                        if mode == "replica"
                        else (
                            n / max(1.0, self.p.mean[j])
                            if mode == "capacity"
                            else float(
                                m
                                == min(
                                    active,
                                    key=lambda mm: self.p.p95[d.edges.index((t, mm))]
                                    / self.g2[d.tasks.index(t)]
                                    - self.p.quality[d.edges.index((t, mm))],
                                )
                            )
                        )
                    )
                )
                vals.append(val)
            if sum(vals) <= 1e-15:
                vals = [
                    reps[m] / max(1.0, self.p.mean[d.edges.index((t, m))])
                    for m in active
                ]
            rr[t] = {m: float(v / sum(vals)) for m, v in zip(active, vals) if v > 0}
        return dict(replicas=reps, routing=rr)

    def centers(self, H):
        return centers(self.d, H)

    def generate(self, H, seen, qualification=False):
        st = time.perf_counter()
        d = self.d
        p = self.p
        stats = Counter()
        budget = set()
        quotas = {"center": 8, "A": 56, "B": 48, "C": 32, "D": 64, "route": 48}
        used = {k: set() for k in quotas}
        pool = {}
        logs = []
        dp_logs = []
        score_seconds = 0.0
        construction = 0

        def ident(c):
            return candidate_identity(d, c)

        def score(cs, op, temporary=False):
            nonlocal score_seconds
            output = []
            pending = []
            keys = []
            for c in cs:
                if c is None:
                    stats["uncovered_reject"] += 1
                    continue
                key = ident(c)
                group = (
                    "route"
                    if op.startswith("route")
                    else "center" if op == "center" else op[0]
                )
                if key not in used[group] and len(used[group]) >= quotas[group]:
                    stats["quota_reject_" + group] += 1
                    continue
                if key not in budget:
                    if len(budget) >= 256:
                        stats["score_budget_reject"] += 1
                        continue
                    budget.add(key)
                used[group].add(key)
                keys.append((key, c))
                if key in self.cache:
                    stats["cache_hits"] += 1
                elif key not in {k for k, _ in pending}:
                    pending.append((key, c))
            if pending:
                tt = time.perf_counter()
                diag = p.score(np.array([self.unchecked(c) for _, c in pending]), True)
                duration = time.perf_counter() - tt
                score_seconds += duration
                self.total_seconds += duration
                self.total_calls += len(pending)
                stats["workprior_calls"] += len(pending)
                for j, (key, c) in enumerate(pending):
                    cost = float(diag["cost"][j])
                    risk = float(max(diag["tail"][j] / self.g2) - 1.0)
                    # Finite allocation eligibility risk: every replica needs work.
                    expected = {
                        m: sum(
                            sum(r["task"] == t for r in p.rows)
                            * c["routing"][t].get(m, 0.0)
                            for t in d.tasks
                        )
                        for m in c["replicas"]
                    }
                    usage = max(
                        (
                            max(0.0, n - expected[m]) / n
                            for m, n in c["replicas"].items()
                        ),
                        default=0.0,
                    )
                    risk = max(risk, usage) if usage > 0 else risk
                    self.cache[key] = (cost, risk)
                    logs.append(
                        dict(
                            identity=key,
                            operation=op,
                            candidate=c,
                            prior_cost=cost,
                            prior_risk=risk,
                            temporary=temporary,
                            hard_valid=d.valid(self.unchecked(c)),
                        )
                    )
                while len(self.cache) > 4096:
                    self.cache.popitem(last=False)
            for key, c in keys:
                if key in self.cache:
                    output.append((c, *self.cache[key]))
            if len(p.route_cache) > 8192:
                p.route_cache.clear()
            return output

        def put(cs, op, parent, target=None):
            nonlocal construction
            valid = []
            for c in cs:
                construction += 1
                if construction > 4096:
                    stats["construction_cap"] += 1
                    return
                if c is None:
                    stats["uncovered_reject"] += 1
                    continue
                if not d.valid(self.unchecked(c)):
                    stats["hard_reject"] += 1
                    continue
                key = ident(c)
                if key in seen:
                    stats["evaluated_reject"] += 1
                    continue
                if key in pool:
                    stats["pool_duplicate"] += 1
                    continue
                valid.append(c)
            for c, cost, risk in score(valid, op):
                key = ident(c)
                pool[key] = dict(
                    vector=self.unchecked(c),
                    cost=cost,
                    risk=risk,
                    operation=op,
                    parent_evaluation=parent,
                    target=target,
                )
                stats["generated_" + op] += 1

        def exchange(c, parent, target):
            base = score([c], "D_temporary", True)
            if not base:
                return
            basecost = base[0][1]
            groups = []
            for m, n in c["replicas"].items():
                opts = []
                variants = []
                removals = []
                for k in range(n + 1):
                    reps = c["replicas"].copy()
                    reps[m] -= k
                    fixed = self.repair(reps, c["routing"])
                    if fixed is not None:
                        variants.append(fixed)
                        removals.append(k)
                scored = score(variants, "D_marginal", True)
                # Score preserves order for these unique options; identify explicitly.
                for fixed, cost, risk in scored:
                    k = n - fixed["replicas"].get(m, 0)
                    coverage = sum(
                        1 << j
                        for j, t in enumerate(d.tasks)
                        if any((t, mm) in d.edges for mm in fixed["replicas"])
                    )
                    # Coverage of THIS model's remaining state for DP OR union.
                    own = sum(
                        1 << j
                        for j, t in enumerate(d.tasks)
                        if n - k > 0 and (t, m) in d.edges
                    )
                    opts.append(
                        dict(
                            remove=k,
                            memory=k * d.config["models"][m]["single_memory_mib"],
                            cost=cost - basecost,
                            coverage=own,
                        )
                    )
                if not opts:
                    return
                groups.append((m, opts))
            paths, di = cover_dp(
                groups,
                max(0, d.memory(c["replicas"]) - 32768),
                max(0, sum(c["replicas"].values()) - 12),
                (1 << len(d.tasks)) - 1,
            )
            di.update(
                parent=parent,
                target=target,
                temporary_memory_G=d.memory(c["replicas"]) / 1024.0,
                temporary_replicas=c["replicas"],
            )
            dp_logs.append(di)
            for _, rem in paths:
                reps = c["replicas"].copy()
                for m, k in rem:
                    reps[m] -= k
                variants = [
                    self.repair(reps, c["routing"], mode)
                    for mode in ["inherit", "replica", "capacity", "task_cost"]
                ]
                put(variants, "D_exchange", parent, target)

        def submit(c, op, parent, target=None, templates=False):
            if c is None:
                return
            if (
                d.memory(c["replicas"]) > 32768 + 1e-8
                or sum(c["replicas"].values()) > 12
            ):
                stats["temporary_overbudget"] += 1
                exchange(c, parent, target)
                return
            variants = [c]
            if templates:
                variants += [
                    self.repair(c["replicas"], c["routing"], mode)
                    for mode in ["replica", "capacity", "task_cost"]
                ]
            put(variants, op, parent, target)

        for center in self.centers(H):
            if len(budget) >= 256 or construction >= 4096:
                break
            start_budget = len(budget)
            c = copy.deepcopy(center["candidate"])
            parent = center["evaluation_index"]
            reps = c["replicas"]
            routes = c["routing"]
            base = score([c], "center")
            if not base:
                continue
            # State-dependent generalist shared task work prioritizes offload.
            w, n = p.arrays([self.unchecked(c)])
            work = w[0] * p.mean * p.count[p.ti] / p.horizon
            task_work = {
                t: sum(
                    work[j]
                    for j, (tt, m) in enumerate(d.edges)
                    if tt == t and d.config["models"][m]["role"] == "generalist"
                )
                for t in d.tasks
            }
            A = sorted(
                [
                    (task_work[t], t, m)
                    for t, m in d.edges
                    if d.config["models"][m]["role"] == "specialist"
                    and any(
                        d.config["models"][g]["role"] == "generalist" and v > 0
                        for g, v in routes[t].items()
                    )
                    and reps.get(m, 0) < 3
                ],
                reverse=True,
            )
            B = sorted(
                [m for m in d.models if d.config["models"][m]["role"] == "generalist"],
                key=lambda m: (
                    -sum(
                        routes[t].get(s, 0) > 0 and (t, m) in d.edges
                        for t in d.tasks
                        for s in reps
                        if d.config["models"][s]["role"] == "specialist"
                    ),
                    m,
                ),
            )
            busy = (work @ p.M) / n[0]
            C = sorted(
                [m for m in reps if reps[m] < 3],
                key=lambda m: (-busy[d.models.index(m)], m),
            )
            targets = []
            for j in range(8):
                for op, items in [("A", A), ("B", B), ("C", C)]:
                    if j < len(items) and len(targets) < 8:
                        targets.append((op, items[j]))
            for op, target in targets:
                if len(budget) >= min(256, start_budget + 85) or construction >= 4096:
                    break
                stats["targets_" + op] += 1
                if op == "A":
                    _, t, m = target
                    newrep = reps.copy()
                    newrep[m] = reps.get(m, 0) + 1
                    for shift in STEPS:
                        rr = copy.deepcopy(routes)
                        rr[t] = {mm: v * (1 - shift) for mm, v in rr[t].items()}
                        rr[t][m] = rr[t].get(m, 0) + shift
                        submit(self.repair(newrep, rr), "A_offload", parent, m)
                        if len(budget) >= min(256, start_budget + 85):
                            break
                elif op == "C":
                    m = target
                    newrep = reps.copy()
                    newrep[m] += 1
                    submit(self.repair(newrep, routes), "C_expand", parent, m, True)
                    for t in d.tasks:
                        if (t, m) not in d.edges:
                            continue
                        for shift in (0.1, 0.25, 0.5):
                            rr = copy.deepcopy(routes)
                            rr[t] = {mm: v * (1 - shift) for mm, v in rr[t].items()}
                            rr[t][m] = rr[t].get(m, 0) + shift
                            submit(self.repair(newrep, rr), "C_expand", parent, m)
                            if len(budget) >= min(256, start_budget + 85):
                                break
                        if len(budget) >= min(256, start_budget + 85):
                            break
                else:
                    m = target
                    newrep = reps.copy()
                    newrep[m] = max(1, newrep.get(m, 0))
                    beam = [(self.repair(newrep, routes), frozenset())]
                    tasks = [
                        t
                        for t in d.tasks
                        if (t, m) in d.edges
                        and any(
                            d.config["models"][s]["role"] == "specialist"
                            and routes[t].get(s, 0) > 0
                            for s in reps
                        )
                    ]
                    for depth in range(len(tasks)):
                        extensions = []
                        for bc, merged in beam:
                            for t in tasks:
                                if t in merged:
                                    continue
                                nr = bc["replicas"].copy()
                                rr = copy.deepcopy(bc["routing"])
                                rr[t] = {m: 1.0}
                                for s in list(nr):
                                    if d.config["models"][s][
                                        "role"
                                    ] == "specialist" and not any(
                                        rr[tt].get(s, 0) > 0 for tt in d.tasks
                                    ):
                                        del nr[s]
                                fixed = self.repair(nr, rr)
                                if fixed:
                                    submit(fixed, "B_consolidate", parent, m)
                                    extensions.append((fixed, merged | {t}))
                                if len(budget) >= min(256, start_budget + 85):
                                    break
                            if len(budget) >= min(256, start_budget + 85):
                                break
                        scored = score([v[0] for v in extensions], "B_beam", True)
                        costs = {ident(v[0]): v[1] for v in scored}
                        beam = sorted(
                            (v for v in extensions if ident(v[0]) in costs),
                            key=lambda v: costs[ident(v[0])],
                        )[:3]
                        if not beam or len(budget) >= min(256, start_budget + 85):
                            break
        # Separate Route quota, round robin over centers/tasks/model pairs.
        # Same original eleven fractions; endpoint first is frozen to retain
        # full-transfer opportunities under a bounded quota.
        pairs = []
        for center in self.centers(H):
            c = center["candidate"]
            for t in d.tasks:
                for src, w in c["routing"][t].items():
                    if w <= 0:
                        continue
                    for dst in c["replicas"]:
                        if dst != src and (t, dst) in d.edges:
                            pairs.append((center, t, src, dst))
        for step in (1.0, 0.04, 0.08, 0.10, 0.16, 0.20, 0.25, 0.40, 0.50, 0.60, 0.80):
            for center, t, src, dst in pairs:
                if len(used["route"]) >= 48 or len(budget) >= 256:
                    break
                c = center["candidate"]
                rr = copy.deepcopy(c["routing"])
                mass = rr[t][src] * step
                rr[t][src] -= mass
                rr[t][dst] = rr[t].get(dst, 0) + mass
                put(
                    [self.repair(c["replicas"], rr)],
                    "route_transfer",
                    center["evaluation_index"],
                    dst,
                )
            if len(used["route"]) >= 48 or len(budget) >= 256:
                break
        eligible = any(r["eligible_G2"] for r in H)
        vals = list(pool.values())
        if qualification and vals:
            scale = max(float(np.ptp([-r["U"] for r in H])), 1e-8)
            riskscale = max(
                float(
                    np.ptp(
                        [
                            max(r["Vmax"] - 1.0, 1.0 if r["unused_replicas"] else -1.0)
                            for r in H
                        ]
                    )
                ),
                1e-8,
            )
            key = (
                (lambda v: (v["risk"], v["cost"]))
                if not eligible
                else (
                    lambda v: (
                        v["cost"] / scale + max(0.0, v["risk"]) / riskscale,
                        v["cost"],
                    )
                )
            )
        else:
            key = lambda v: v["cost"]
        chosen = min(vals, key=key) if vals else None
        stats.update(
            unique_scoring_candidates=len(budget),
            pool_size=len(pool),
            construction_attempts=construction,
        )
        return vals, dict(
            stats=dict(stats),
            dp=dp_logs,
            workprior_scores=logs,
            seconds=time.perf_counter() - st,
            workprior_seconds=score_seconds,
            dp_seconds=sum(v["seconds"] for v in dp_logs),
            centers=[v["evaluation_index"] for v in self.centers(H)],
            selection="original_prior_cost",
            quota_usage={k: len(v) for k, v in used.items()},
            candidates=[
                dict(
                    identity=k,
                    **{
                        kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                        for kk, vv in v.items()
                    },
                )
                for k, v in pool.items()
            ],
        )
