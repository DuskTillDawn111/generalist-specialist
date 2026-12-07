"""Bounded randomized feasible MILP sampling, never a legal-deployment table."""

import time
import numpy as np
from .linear import LinearModel


class GenerationFailure(RuntimeError):
    pass


class HardInfeasible(GenerationFailure):
    pass


class Sampler:
    def __init__(self, domain, seconds=0.2, retries=4):
        self.domain, self.seconds, self.retries = domain, seconds, retries
        self.generated = (
            {}
        )  # Only actually generated states, at most one per returned candidate.
        self.calls = []
        self.joint_candidates = 0
        self.state_constructions = 0

    def remember(self, x):
        r = self.domain.decode(x)["replicas"]
        k = tuple(r.get(m, 0) for m in self.domain.models)
        self.generated.setdefault(k, r.copy())
        self.state_constructions += 1
        self.joint_candidates += 1
        return x

    def anchors(self):
        d = self.domain
        for m in d.models:
            if all((t, m) in d.edges for t in d.tasks):
                for n in d.states[m]:
                    if n and d.memory({m: n}) <= 32768 and n <= 12:
                        yield self.remember(
                            d.encode(
                                dict(
                                    replicas={m: n},
                                    routing={t: {m: 1.0} for t in d.tasks},
                                )
                            )
                        )

    def sample(self, rng, distinct=False, role=None):
        d = self.domain
        for attempt in range(self.retries):
            st = time.perf_counter()
            model = LinearModel()
            model.variables(d.d, d.lb, d.ub, d.integrality)
            for row, lo, hi in zip(d.A, d.lower, d.upper):
                model.constraint(dict(enumerate(row)), lo, hi)
            for m in d.models:
                for idx in d.blocks[m]:
                    model.cost[idx] = float(rng.normal())
            if role == "specialist":
                for m in d.models:
                    if d.config["models"][m].get("role") != "specialist":
                        model.constraint({d.blocks[m][0]: 1}, 1, 1)
            elif role == "mixed":
                for target in ("generalist", "specialist"):
                    ids = [
                        d.blocks[m][0]
                        for m in d.models
                        if d.config["models"][m].get("role") == target
                    ]
                    model.constraint(dict.fromkeys(ids, 1.0), upper=len(ids) - 1)
            if distinct:
                # Only bounded initial/restart requests exclude already generated states.
                for old in list(self.generated)[-16:]:
                    model.constraint(
                        {
                            d.blocks[m][d.states[m].index(k)]: 1
                            for m, k in zip(d.models, old)
                        },
                        upper=len(d.models) - 1,
                    )
            build = time.perf_counter() - st
            x, info = model.solve(self.seconds)
            info.update(
                kind="feasibility",
                attempt=attempt,
                distinct=distinct,
                role=role,
                build_seconds=build,
            )
            self.calls.append(info)
            if x is not None:
                try:
                    r = d.decode(x)["replicas"]
                    return self.remember(d.route_sample(rng, r))
                except ValueError as error:
                    info["decode_failure"] = str(error)
            # Restrictions/no-goods infeasible does not prove the complete domain infeasible.
            if info["status"] == 2 and not distinct and role is None:
                raise HardInfeasible("Complete hard-domain MILP proved infeasible")
        if self.generated:
            keys = list(self.generated)
            r = self.generated[keys[int(rng.integers(len(keys)))]]
            self.calls.append(
                dict(kind="known_generated_state_reroute", role=role, distinct=distinct)
            )
            return self.remember(d.route_sample(rng, r))
        raise GenerationFailure(
            "Bounded feasible MILP attempts found no candidate; no claim of infeasibility"
        )
