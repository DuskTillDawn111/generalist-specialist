"""Linear deployment domain. Memory is explicitly single-copy times replicas.

Features: continuous routes scaled to [-1,1], then one-hot replica states.
No constraint requires both a generalist and a specialist.
"""

import numpy as np


class Domain:
    def __init__(self, config):
        if config.get("fixed_replicas") is not None or config.get("no_split", False):
            raise ValueError(
                "PWAS-NE protocol requires unrestricted continuous joint domain"
            )
        if config["memory_budget_mib"] != 32768 or any(
            v["states"] != [0, 1, 2, 3] for v in config["models"].values()
        ):
            raise ValueError("Expected frozen 32G / states0..3 domain")
        self.no_split = False
        self.config = config
        self.models = tuple(config["models"])
        self.tasks = tuple(config["tasks"])
        self.states = {m: tuple(config["models"][m]["states"]) for m in self.models}
        if not self.tasks or not self.models:
            raise ValueError("nonempty model/task domain required")
        for m, states in self.states.items():
            if (
                0 not in states
                or len(set(states)) != len(states)
                or any(type(k) is not int or k < 0 for k in states)
            ):
                raise ValueError("invalid replica state set")
            memory = config["models"][m]["single_memory_mib"]
            if not np.isfinite(memory) or memory <= 0:
                raise ValueError("invalid single-copy memory")
        self.edges = tuple(
            (t, m)
            for t in self.tasks
            for m in self.models
            if t in config["models"][m]["tasks"]
        )
        self.nc = len(self.edges)
        self.blocks = {}
        cursor = self.nc
        for m in self.models:
            self.blocks[m] = tuple(range(cursor, cursor + len(self.states[m])))
            cursor += len(self.states[m])
        self.d = cursor
        self.lb = np.r_[-np.ones(self.nc), np.zeros(self.d - self.nc)]
        self.ub = np.ones(self.d)
        self.integrality = np.r_[np.zeros(self.nc), np.ones(self.d - self.nc)]
        self.A, self.lower, self.upper = self._constraints()

    def _constraints(self):
        aa, lo, hi = [], [], []

        def add(row, lower, upper):
            aa.append(row)
            lo.append(lower)
            hi.append(upper)

        for m in self.models:
            row = np.zeros(self.d)
            row[list(self.blocks[m])] = 1
            add(row, 1, 1)
        for t in self.tasks:
            ids = [i for i, (tt, _) in enumerate(self.edges) if tt == t]
            if not ids:
                raise ValueError("uncovered task: " + t)
            row = np.zeros(self.d)
            row[ids] = 0.5
            add(row, 1 - 0.5 * len(ids), 1 - 0.5 * len(ids))
        for i, (_, m) in enumerate(self.edges):
            # r + z_off <= 1; r=(v+1)/2.
            row = np.zeros(self.d)
            row[i] = 0.5
            row[self.blocks[m][self.states[m].index(0)]] = 1
            add(row, -np.inf, 0.5)
        row = np.zeros(self.d)
        for m in self.models:
            for idx, k in zip(self.blocks[m], self.states[m]):
                row[idx] = k * self.config["models"][m]["single_memory_mib"]
        budget = self.config["memory_budget_mib"]
        if not np.isfinite(budget) or budget <= 0:
            raise ValueError("invalid memory budget")
        add(row / budget, -np.inf, 1)
        row = np.zeros(self.d)
        for m in self.models:
            row[list(self.blocks[m])] = self.states[m]
        add(row, -np.inf, 12.0)
        return np.array(aa), np.array(lo), np.array(hi)

    def memory(self, replicas):
        return float(
            sum(
                self.config["models"][m]["single_memory_mib"] * n
                for m, n in replicas.items()
            )
        )

    def valid(self, v, tolerance=1e-6):
        v = np.asarray(v, float)
        if v.shape != (self.d,) or not np.isfinite(v).all():
            return False
        residual = self.A @ v
        return bool(
            (v >= self.lb - tolerance).all()
            and (v <= self.ub + tolerance).all()
            and (residual >= self.lower - tolerance).all()
            and (residual <= self.upper + tolerance).all()
            and (abs(v[self.nc :] - np.rint(v[self.nc :])) <= tolerance).all()
        )

    def encode(self, candidate):
        v = -np.ones(self.d)
        v[self.nc :] = 0
        if set(candidate["replicas"]) - set(self.models):
            raise ValueError("unknown model")
        if set(candidate["routing"]) != set(self.tasks):
            raise ValueError("routing task set mismatch")
        for t, routes in candidate["routing"].items():
            if any((t, m) not in self.edges for m in routes):
                raise ValueError("unknown or unsupported route")
            if any(not np.isfinite(w) or w < 0 for w in routes.values()):
                raise ValueError("invalid routing weight")
            if not np.isclose(sum(routes.values()), 1.0, atol=1e-8, rtol=0):
                raise ValueError("routing weights must sum to one")
        for m in self.models:
            k = candidate["replicas"].get(m, 0)
            if type(k) is not int:
                raise ValueError("replica count must be an integer")
            v[self.blocks[m][self.states[m].index(k)]] = 1
        for i, (t, m) in enumerate(self.edges):
            v[i] = 2 * candidate["routing"][t].get(m, 0) - 1
        if not self.valid(v):
            raise ValueError("infeasible candidate")
        return v

    def decode(self, v):
        v = np.asarray(v, float)
        if not self.valid(v):
            raise ValueError("infeasible encoded candidate")
        replicas = {}
        for m in self.models:
            n = self.states[m][int(np.argmax(v[list(self.blocks[m])]))]
            if n:
                replicas[m] = n
        routing = {t: {} for t in self.tasks}
        for i, (t, m) in enumerate(self.edges):
            value = max(0.0, min(1.0, float((v[i] + 1) / 2))) if m in replicas else 0.0
            if value > 0:
                routing[t][m] = value
        for weights in routing.values():
            total = sum(weights.values())
            if total <= 0:
                raise ValueError("empty task route")
            for m in weights:
                weights[m] /= total
        return dict(
            replicas=replicas, routing=routing, routing_policy="swrr_then_replica_rr"
        )

    def deployments(self):
        raise RuntimeError("PWAS-NE forbids full deployment enumeration")

    def grid_points(self, *args):
        raise RuntimeError("PWAS-NE forbids full joint grid enumeration")

    def route_sample(self, rng, replicas):
        routing = {}
        for t in self.tasks:
            active = [m for m in replicas if (t, m) in self.edges]
            w = rng.dirichlet(np.ones(len(active)))
            if rng.random() < 0.25:
                w[:] = 0
                w[int(rng.integers(len(active)))] = 1
            routing[t] = dict(zip(active, w.tolist()))
        return self.encode(dict(replicas=replicas, routing=routing))
