"""Cheap fluid acquisition prior; never executes the event simulator.

Uses frozen solo profiles, quality and concurrency coefficients. Binned work,
mean occupancy and a fluid queue approximate the expensive full FIFO replay.
Every selected candidate still requires one charged full replay.
"""

from itertools import product
import numpy as np


class WorkPrior:
    def __init__(self, domain, config, model, bank, rows, horizon):
        self.domain, self.config, self.model = domain, config, model
        self.horizon = horizon
        self.bank, self.rows = bank, rows
        self.route_cache = {}
        self.exact_quality = True
        self.enriched = True
        self.edges = domain.edges
        self.mi = np.array([domain.models.index(m) for t, m in self.edges])
        self.ti = np.array([domain.tasks.index(t) for t, m in self.edges])
        self.ci = np.array(
            [
                [tuple(c) for c in model["service"]["categories"]].index((m, t))
                for t, m in self.edges
            ]
        )
        ne, nm, nt = len(self.edges), len(domain.models), len(domain.tasks)
        self.M = np.eye(nm)[self.mi]
        self.T = np.eye(nt)[self.ti]
        self.count = np.array([sum(r["task"] == t for r in rows) for t in domain.tasks])
        self.beta = self.count / max(1, sum(self.count))
        self.mean, self.p95, self.quality = np.zeros(ne), np.zeros(ne), np.zeros(ne)
        self.work = np.zeros((60, ne))
        self.hist = np.zeros((60, nt))
        for j, (t, m) in enumerate(self.edges):
            rr = [r for r in rows if r["task"] == t]
            vals = np.array(
                [
                    model["service"]["profiles"]["|".join((m, t, r["profile_id"]))][
                        "native_ms"
                    ]
                    for r in rr
                ]
            )
            factor = model["baseline_factors"][self.ci[j]]
            vals = vals * factor
            self.mean[j] = np.mean(vals) if len(vals) else 0
            self.p95[j] = np.quantile(vals, 0.95) if len(vals) else 0
            bins = np.minimum(
                59, np.array([int(r["arrival_ms"] / horizon * 60) for r in rr], int)
            )
            self.work[:, j] = np.bincount(bins, weights=vals, minlength=60)
            self.hist[:, self.ti[j]] = np.bincount(bins, minlength=60)
            records = [bank["records"][m][t][r["profile_id"]] for r in rr]
            lo, hi = config["quality_anchors"][t]
            q = 1 - sum(x["errors"] for x in records) / max(
                1e-12, sum(x["reference_units"] for x in records)
            )
            self.quality[j] = (q - lo) / (hi - lo) if len(rr) else 0
        cats = model["service"]["categories"]
        n = len(cats)
        width = 4 if model.get("peer_mode") == "task" else n
        theta = np.asarray(model["concurrency_correction"]["theta"])
        columns = (
            [("asr", "image", "ocr", "text").index(t) for t, m in self.edges]
            if width == 4
            else self.ci
        )
        self.interaction = theta[: n * width].reshape(n, width)[self.ci][:, columns]
        self.high = theta[n * width :][self.ci]
        self.latref = np.array(
            [config["latency_reference_ms"][t] for t in domain.tasks]
        )
        self.pcoef = np.asarray(model["power"]["coefficients"])[self.ci]
        self.calls = 0

    def arrays(self, vectors):
        X = np.asarray(vectors)
        w = np.maximum(0.0, (X[:, : self.domain.nc] + 1) / 2)
        replica = np.array(
            [
                [
                    sum(
                        X[k, i] * s
                        for i, s in zip(self.domain.blocks[m], self.domain.states[m])
                    )
                    for m in self.domain.models
                ]
                for k in range(len(X))
            ]
        )
        return w, np.maximum(1, replica)

    def score(self, vectors):
        if not len(vectors):
            return np.empty(0)
        self.calls += len(vectors)
        w, n = self.arrays(vectors)
        dt = self.horizon / 60
        # Iterated average occupancy; shared-model categories compete for the
        # same replica capacity. No per-request routing/completion is computed.
        native = w * self.mean * self.count[self.ti] / self.horizon
        occ = native.copy()
        slow = np.ones_like(w)
        for _ in range(4):
            peers = occ @ self.interaction.T
            peers -= occ * np.diag(self.interaction)[None, :] / n[:, self.mi]
            peers += (
                occ.sum(axis=1)
                >= self.model["high_overlap_correction"]["minimum_active"]
            )[:, None] * self.high
            slow = np.exp(-np.clip(peers, -2, 2))
            work = native * slow
            busy = work @ self.M
            occ = work / np.maximum(1, busy / n)[:, self.mi]
        queued = np.zeros((len(w), len(self.domain.models)))
        delays = []
        for h in range(60):
            incoming = (w * self.work[h] * slow) @ self.M / n
            # FIFO fluid midpoint waiting approximation, plus input p95.
            wait = queued + np.maximum(0, incoming - dt) * 0.5
            task_delay = (w * (self.p95 * slow + wait[:, self.mi])) @ self.T
            delays.append(task_delay)
            queued = np.maximum(0, queued + incoming - dt)
        delays = np.stack(delays, axis=1)
        # Weighted mean and tail over nonempty bins capture burst concentration.
        tail = np.zeros((len(w), len(self.domain.tasks)))
        for t in range(len(self.domain.tasks)):
            valid = self.hist[:, t] > 0
            if not valid.any():
                continue
            order = np.argsort(delays[:, valid, t], axis=1)
            weights = np.broadcast_to(self.hist[valid, t], order.shape)
            cum = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
            idx = np.argmax(cum >= 0.95 * self.count[t], axis=1)
            tail[:, t] = np.take_along_axis(
                np.take_along_axis(delays[:, valid, t], order, axis=1),
                idx[:, None],
                axis=1,
            )[:, 0]
        D = (tail / self.latref * self.beta).sum(axis=1)
        P = (w * self.quality * self.beta[self.ti]).sum(axis=1)
        if self.exact_quality:
            P = self.routed_quality(w)
        power = self.model["power"]
        idle = power["idle_w"]
        cap = power["cap_w"]
        E = (idle + (cap - idle) * (-np.expm1(-(occ @ self.pcoef)))) / self.config[
            "reference_power_w"
        ]
        E *= 1 + queued.max(axis=1) / self.horizon
        weights = self.config["weights"]
        return weights[1] * D + weights[2] * E - weights[0] * P

    def routed_quality(self, w):
        """Exact known-input quality under SWRR, without serving simulation.

        Cache by task and weight tuple, since replica counts affect service but
        not which family receives a request. No latency/energy label is read.
        """
        out = np.zeros(len(w))
        for ti, t in enumerate(self.domain.tasks):
            ids = sorted(
                [i for i, (tt, m) in enumerate(self.edges) if tt == t],
                key=lambda i: self.edges[i][1],
            )
            keys = [(t, tuple(v)) for v in w[:, ids]]
            missing = list(dict.fromkeys(k for k in keys if k not in self.route_cache))
            rr = [r for r in self.rows if r["task"] == t]
            if missing:
                weights = np.array([k[1] for k in missing])
                credits = np.zeros_like(weights)
                live = weights > 0
                total = weights.sum(axis=1)
                err = np.zeros(len(missing))
                units = err.copy()
                for r in rr:
                    credits += weights
                    selected = np.argmax(np.where(live, credits, -np.inf), axis=1)
                    credits[np.arange(len(missing)), selected] -= total
                    records = [
                        self.bank["records"][self.edges[i][1]][t][r["profile_id"]]
                        for i in ids
                    ]
                    err += np.array([z["errors"] for z in records])[selected]
                    units += np.array([z["reference_units"] for z in records])[selected]
                lo, hi = self.config["quality_anchors"][t]
                q = (
                    (1 - err / np.maximum(units, 1e-12) - lo) / (hi - lo)
                    if rr
                    else np.zeros(len(missing))
                )
                self.route_cache.update(zip(missing, q.tolist()))
            out += self.beta[ti] * np.array([self.route_cache[k] for k in keys])
        return out

    def pool(self, deployments):
        """Enumerate feasible placements, not expensive objective values."""
        pool = []
        d = self.domain
        for replicas in deployments:
            active = {
                t: [m for m in d.models if m in replicas and (t, m) in d.edges]
                for t in d.tasks
            }
            # Hard routes include quality/latency optima and all task choices.
            # Remove idle-only duplicates later using canonical vector identity.
            for choice in product(*(active[t] for t in d.tasks)):
                routing = {t: {m: 1.0} for t, m in zip(d.tasks, choice)}
                # Skip idle replicas: they cannot improve the warm-serving
                # objective. Their initial/random candidates remain legal.
                if set(choice) != set(replicas):
                    continue
                pool.append(d.encode(dict(replicas=replicas, routing=routing)))
            for exponent in (0.0, 1.0):
                routing = {}
                for t in d.tasks:
                    ms = active[t]
                    vals = np.array(
                        [
                            replicas[m]
                            / max(self.mean[d.edges.index((t, m))], 1.0) ** exponent
                            for m in ms
                        ]
                    )
                    routing[t] = dict(zip(ms, (vals / vals.sum()).tolist()))
                pool.append(d.encode(dict(replicas=replicas, routing=routing)))
            if self.enriched:
                # Mix a task-specialized low isolated-cost route with the
                # neutral replica allocation, across all tasks and one task.
                # This exposes simultaneous splits before a placement has
                # already become an incumbent.
                hard = {}
                proportional = {}
                for t in d.tasks:
                    ms = active[t]
                    ii = [d.edges.index((t, m)) for m in ms]
                    cost = (
                        self.p95[ii] / self.config["latency_reference_ms"][t]
                        - self.quality[ii]
                    )
                    chosen = ms[int(np.argmin(cost))]
                    hard[t] = {m: float(m == chosen) for m in ms}
                    den = sum(replicas[m] for m in ms)
                    proportional[t] = {m: replicas[m] / den for m in ms}
                for blend in (0.25, 0.5, 0.75):
                    mix = {
                        t: {
                            m: (1 - blend) * hard[t][m] + blend * proportional[t][m]
                            for m in active[t]
                        }
                        for t in d.tasks
                    }
                    pool.append(d.encode(dict(replicas=replicas, routing=mix)))
                for task in d.tasks:
                    if len(active[task]) < 2:
                        continue
                    for blend in (0.5, 1.0):
                        mix = {t: dict(hard[t]) for t in d.tasks}
                        mix[task] = {
                            m: (1 - blend) * hard[task][m]
                            + blend * proportional[task][m]
                            for m in active[task]
                        }
                        pool.append(d.encode(dict(replicas=replicas, routing=mix)))
        return pool
