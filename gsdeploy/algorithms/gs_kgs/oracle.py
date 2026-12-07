"""Same formal arithmetic/order, adding exclusive subphase clocks only."""

from tools.gs_pwas_20261203.common import engine, sha
from .quality import Quality
from pathlib import Path
from collections import Counter
import time
import numpy as np


class Oracle:
    """Identical original arithmetic; formal references now follow configured task count."""

    def __init__(self, domain, scene, output):
        self.domain, self.scene, self.output = domain, scene, Path(output)
        self.quality = Quality(domain, scene)
        self.calls = 0

    def evaluate(self, x):
        from tools.unified_predictor_20261202.runtime import physical
        from tools.pwas_full_20261112.oracle import route

        begin = time.perf_counter()
        d, s = self.domain, self.scene
        canonical_begin = time.perf_counter()
        candidate = engine.canonical(d.decode(x))
        d.encode(candidate)
        canonical_seconds = time.perf_counter() - canonical_begin
        predictor_begin = time.perf_counter()
        prediction = physical(candidate, s["rows"], s["horizon_ms"], d.config)
        v6_seconds = time.perf_counter() - predictor_begin
        physical_seconds = time.perf_counter() - begin
        post_begin = time.perf_counter()
        aliases, trace = route(candidate, s["rows"])
        quality = self.quality.actual(trace)
        arrays = prediction["arrays"]
        arrival = np.array([r["arrival_ms"] for r in trace])
        response = arrays["end_ms"] - arrival
        per_task = {}
        D = 0.0
        N = len(trace)
        for t, ref in engine.references(len(d.tasks)).items():
            ids = [i for i, r in enumerate(trace) if r["task"] == t]
            p95 = float(np.quantile(response[ids], 0.95))
            per_task[t] = dict(N=len(ids), p95_ms=p95, **ref)
            D += len(ids) / N * p95 / ref["S2"]
        used = Counter(r["model"] for r in trace)
        unused = [a for a in aliases if a not in used]
        eligible = not unused and all(
            v["N"] >= 20 and v["p95_ms"] <= v["G2"] + 1e-8 for v in per_task.values()
        )
        Vmax = max(v["p95_ms"] / v["G2"] for v in per_task.values())
        memory = d.memory(candidate["replicas"])
        if memory != prediction["memory_mib"] or memory > 32768:
            raise RuntimeError("Inconsistent component memory accounting")
        eligibility_seconds = time.perf_counter() - post_begin
        save_begin = time.perf_counter()
        self.calls += 1
        event = self.output / "events" / f"{self.calls:05d}.npz"
        event.parent.mkdir(parents=True, exist_ok=True)
        if event.exists():
            raise FileExistsError(event)
        np.savez(event, **arrays)
        event_save_seconds = time.perf_counter() - save_begin
        utility_begin = time.perf_counter()
        A = N / 42778.0
        AP = A * quality["P"]
        AD = A * D
        E = prediction["energy_j"] / 7466888.7
        M = memory / 32768.0
        U = AP - 1.60 * AD - 0.05 * E - 0.06 * M
        utility_seconds = time.perf_counter() - utility_begin
        hash_begin = time.perf_counter()
        event_sha = sha(event)
        event_hash_seconds = time.perf_counter() - hash_begin
        return dict(
            status="ok",
            candidate=candidate,
            evaluation_index=self.calls,
            cache_hit=False,
            N=N,
            P=quality["P"],
            D=D,
            AP=AP,
            AD=AD,
            E=E,
            M=M,
            U=U,
            f=-U if eligible else 1e3 + Vmax,
            energy_j=prediction["energy_j"],
            memory_mib=memory,
            eligible_G2=eligible,
            SLO_G2=all(v["p95_ms"] <= v["G2"] + 1e-8 for v in per_task.values()),
            role_valid=not unused,
            unused_replicas=unused,
            Vmax=Vmax,
            per_task=per_task,
            quality=quality,
            routed_counts=dict(Counter(r["family"] for r in trace)),
            routed_task_model_counts={
                t: dict(Counter(r["family"] for r in trace if r["task"] == t))
                for t in d.tasks
            },
            physical_seconds=physical_seconds,
            evaluation_seconds=time.perf_counter() - begin,
            event_path=str(event),
            event_sha256=event_sha,
            fine_evaluation=dict(
                canonical_seconds=canonical_seconds,
                v6_seconds=v6_seconds,
                formal_eligibility_quality_seconds=eligibility_seconds,
                formal_utility_seconds=utility_seconds,
                event_save_seconds=event_save_seconds,
                event_hash_seconds=event_hash_seconds,
            ),
            predictor_sha256=prediction["predictor_sha256"],
            completion_seconds=prediction["end_ms"] / 1000.0,
            drain_seconds=max(0.0, (prediction["end_ms"] - s["horizon_ms"]) / 1000.0),
            trajectory_sha256=s["trajectory_sha256"],
        )
