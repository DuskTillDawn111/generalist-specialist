"""Frozen scheduling decisions with only H/tick parameterization.

The state supplied here is a read-only snapshot of native IPC events. No virtual
executor is advanced. Predicted quantities remain internal scheduling features.
"""

import ast
import copy
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys
import textwrap
import types

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "gsdeploy_gpu_temporal_repeats_20261206"
from . import common, light
from .calendar import FastLight
from .retained import RetainedLight
from . import engine, objective as path_objective, aggregation as aggregate
from .state_view import Path10StateView, make_aggregator
from experiments.formal_temporal_scheduling_comparison.baselines import (
    Profiles,
    public_work,
    jsw_choose,
    INFaaSFixed,
    capacities,
    proteus_fixed,
)
from experiments.c3r_multiload_20261202.state import NativeRuntime as RoutingState
from tools.unified_ocr_quality_20261203.science import layout_for
from .initial_plan import construct

ORIGINALS = dict(
    score=light.Light.score,
    static=engine.Static.__init__,
    candidate=engine.candidate,
    aggregate=path_objective.aggregate,
)


def parameterize(fn, horizon):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    count = 0

    class Change(ast.NodeTransformer):
        def visit_Constant(self, node):
            nonlocal count
            if isinstance(node.value, (int, float)) and node.value in (
                3600000.0,
                60000.0,
            ):
                count += 1
                return ast.copy_location(
                    ast.Constant(
                        value=(
                            float(horizon)
                            if node.value == 3600000.0
                            else float(horizon) / 60
                        )
                    ),
                    node,
                )
            return node

    tree = Change().visit(tree)
    namespace = dict(fn.__globals__)
    exec(
        compile(
            ast.fix_missing_locations(tree),
            "<native-short-window-time-parameterization>",
            "exec",
        ),
        namespace,
    )
    return namespace[fn.__name__], count


def set_horizon(horizon):
    light.Light.score, _ = parameterize(ORIGINALS["score"], horizon)
    engine.Static.__init__, _ = parameterize(ORIGINALS["static"], horizon)
    engine.candidate, _ = parameterize(ORIGINALS["candidate"], horizon)
    path_objective.aggregate, _ = parameterize(ORIGINALS["aggregate"], horizon)
    aggregate.reference_aggregate = path_objective.aggregate


class Snapshot(RoutingState):
    def energy_j(self):
        # Original internal forecast energy on real observed execution intervals.
        # Final metrics exclusively use the separate NVML integral.
        import numpy as np
        from tools.predictor_stability_20261202.power_events import energy

        rows = [
            (r["start_ms"], r["end_ms"], self.cats[r["family"], r["task"]])
            for r in self.finished
        ]
        rows += [(a["start"], self.now, a["cat"]) for a in self.active.values()]
        return float(
            energy(
                self.model["stateful_power"],
                np.array([v[0] for v in rows]),
                np.array([v[1] for v in rows]),
                np.array([v[2] for v in rows], dtype=np.int32),
                self.now,
            )
        )


class Policy:
    def __init__(self, ds, method, horizon=900000):
        self.ds, self.method, self.horizon = ds, method, horizon
        self.scene = json.loads((OUT / f"inputs/{ds}.json").read_text())
        self.dep = json.loads((OUT / f"deployments/{ds}.json").read_text())
        self.layout = layout_for(self.dep["replicas"])
        self.state = Snapshot(self.layout, self.dep["routing"])
        self.state.replica_last_end = {a: -1e12 for a in self.state.aliases}
        self.state.power_state = {}
        self.rows = self.scene["rows"]
        self.plan = list(
            construct(self.layout, self.dep["routing"], self.rows)["families"]
        )
        self.profiles = Profiles(self.layout)
        self.infaas = (
            INFaaSFixed(
                self.profiles,
                self.layout.replicas,
                {
                    t: 100 * (a + 0.5 * (b - a))
                    for t, (a, b) in self.layout.config["quality_anchors"].items()
                },
                {t: self.layout.references[t]["G2"] for t in self.layout.tasks},
            )
            if method == "INFaaS-Resident"
            else None
        )
        self.periodic_done = set()
        self.next_tick = 0.0 if method == "Proteus-Fixed" else 1000.0
        self.period = 60000.0 if method == "Proteus-Fixed" else 1000.0
        self.aggregator = None
        set_horizon(horizon)

    def select(self, state, index):
        raw = self.rows[index]
        kind = self.method
        legal = state.layout.legal[raw["task"]]
        if kind in ["Static", "Proteus-Fixed"]:
            d = dict(
                selected=state.router.select(raw, dict(now_ms=state.now)),
                scores={},
                full_calls=0,
                light_calls=0,
            )
        elif kind in ["JSW", "INFaaS-Resident"]:
            obs = public_work(state, self.profiles)
            native = (
                jsw_choose(raw, obs, state.aliases, state.layout.legal)
                if self.infaas is None
                else self.infaas.select(raw, obs)
            )
            d = dict(
                selected=state.aliases[native],
                native_alias=native,
                scores={},
                full_calls=0,
                light_calls=0,
            )
        elif len(legal) == 1:
            d = dict(
                selected=legal[0], scores={legal[0]: 0.0}, full_calls=0, light_calls=0
            )
        elif kind == "Utility-Greedy-Fast":
            d = FastLight(state, self.rows[index:]).decide(
                externality=False, details=False
            )
        elif kind == "Ours":
            if self.aggregator is None:
                self.aggregator = make_aggregator(aggregate.FastAggregator)(
                    state.layout, self.rows
                )
            d = RetainedLight(state, self.rows[index:], self.plan).decide(
                externality=True, details=True
            )
            view = Path10StateView(state)
            result = self.aggregator(d["calendars"], view, legal, self.plan[index])
            view.close()
            d.update(
                selected=result["chosen"],
                endpoint_scores=d["scores"],
                scores=result["scores"],
                path_means={
                    m: sum(p["U"] for p in pp) / 60
                    for m, pp in result["points"].items()
                },
                numeric_fallback=result["numeric_fallback"],
            )
            d["reference"] = None
            d["calendars"] = {}
        else:
            raise ValueError(kind)
        family = d["selected"]
        alias = state.family_aliases[family][
            state.rr[family] % len(state.family_aliases[family])
        ]
        # This keeps the exact matched comparison's family-then-RR contract.
        # Native JSW/INFaaS alias is diagnostic; it did not replace RR historically.
        self.plan[index] = family
        return alias, d

    def periodic(self, state, tick):
        if self.method == "INFaaS-Resident":
            for r in state.finished:
                if r["request_id"] not in self.periodic_done:
                    self.infaas.complete(r)
                    self.periodic_done.add(r["request_id"])
            self.infaas.monitor(state.now, public_work(state, self.profiles))
            return {}
        from collections import Counter

        counts = Counter(
            r["task"] for r in self.rows if tick <= r["arrival_ms"] < tick + 60000.0
        )
        demand = {t: counts[t] / 60 for t in self.layout.tasks}
        cap, pred = capacities(self.layout, self.profiles, demand)
        accuracy = {
            (t, m): v["micro_quality"]
            for (t, m), v in self.profiles.values.items()
            if self.profiles.get(t, m)["p95_ms"] <= self.layout.references[t]["G2"]
        }
        try:
            result = proteus_fixed(
                demand, state.aliases, cap, accuracy, state.router.routing
            )
        except ValueError as exc:
            result = dict(
                routing=copy.deepcopy(state.router.routing),
                fallback=True,
                reason=str(exc),
                attempts=[],
            )
        state.update(result["routing"])
        return dict(result=result, demand=demand, capacity_qps=cap)
