"""Reuse WorkPrior's 60-bin fluid approximation; this is never a physical solver."""

from copy import deepcopy
import numpy as np
from .workprior_fluid import WorkPrior as OriginalWorkPrior


class WorkPrior(OriginalWorkPrior):
    def __init__(self, domain, envelope, scene, quality):
        # Convert the documented task-conditioned coefficient coordinates only
        # for the inherited algebraic acquisition approximation, not any timing
        # or power runtime. Full labels exclusively call unified.runtime.physical.
        timing = deepcopy(envelope["timing_model"])
        cats = timing["service"]["categories"]
        C = len(cats)
        tasks = timing["task_feature_schema"]["task_order"]
        K = len(tasks)
        theta = np.asarray(timing["integrated_correction"]["theta"])
        matrix = theta[C : C * (K + 1)].reshape(C, K)
        columns = [tasks.index(t) for m, t in cats]
        timing["concurrency_correction"] = dict(
            theta=np.r_[matrix[:, columns].reshape(-1), theta[C * (K + 1) :]].tolist()
        )
        timing["peer_mode"] = "category"
        config = deepcopy(domain.config)
        # The old E approximation was normalized by power*horizon. Express it
        # in the declared total-joule normalization before applying the weights.
        config["reference_power_w"] = 450.0
        config["weights"] = [
            quality.A,
            1.60 * quality.A,
            0.05 * 450.0 * scene["horizon_ms"] / 1000.0 / 7466888.7,
            0.06,
        ]
        bank = {"records": {m: {} for m in domain.models}}
        for t, m in domain.edges:
            stat = quality.statistics[t][m]
            bank["records"][m][t] = {
                r["profile_id"]: dict(
                    errors=stat["errors"], reference_units=stat["units"]
                )
                for r in scene["rows"]
                if r["task"] == t
            }
        super().__init__(
            domain, config, timing, bank, scene["rows"], scene["horizon_ms"]
        )
        resident = np.exp(-theta[self.ci])
        self.mean *= resident
        self.p95 *= resident
        self.work *= resident
        if timing["history_mode"] == "none":
            self.high *= 0.0
        self.component_cost = np.zeros(domain.d)
        for m in domain.models:
            for i, n in zip(domain.blocks[m], domain.states[m]):
                self.component_cost[i] = (
                    0.06 * n * domain.config["models"][m]["single_memory_mib"] / 32768.0
                )

    def score(self, vectors):
        if not len(vectors):
            return np.empty(0)
        return super().score(vectors) + np.asarray(vectors) @ self.component_cost
