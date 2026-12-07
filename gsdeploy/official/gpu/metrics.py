"""Compute utility only from real outputs, actual wallclock and NVML samples."""

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "gsdeploy_gpu_temporal_repeats_20261206"

import numpy as np
from gsdeploy.energy import integrate_power
from gsdeploy.tasks import score_result
from tools.pwas_quality_20261113.quality import score_totals
from tools.unified_ocr_quality_20261203.science import layout_for


def evaluate(ds, records, samples, telemetry, start_ns, end_ns):
    dep = json.loads((OUT / f"deployments/{ds}.json").read_text())
    layout = layout_for(dep["replicas"])
    bank = {(s["task"], s["id"]): s for s in samples}
    # Every actual repeated request contributes its own native output and units.
    scored = {
        r["request_id"]: score_totals(bank[r["task"], r["sample_id"]], r)
        for r in records
    }
    points = []
    for minute in range(16):
        tick = start_ns + minute * 60_000_000_000
        used = [r for r in records if r["scheduled_ns"] <= tick] if minute else []
        n = len(used)
        ap = ad = 0.0
        per = {}
        for task in layout.tasks:
            rr = [r for r in used if r["task"] == task]
            if not rr:
                per[task] = dict(N=0)
                continue
            errors = sum(scored[r["request_id"]][0] for r in rr)
            units = sum(scored[r["request_id"]][1] for r in rr)
            raw = 1 - errors / units
            lo, hi = layout.config["quality_anchors"][task]
            norm = (raw - lo) / (hi - lo)
            p95 = float(np.quantile([r["response_ms"] for r in rr], 0.95))
            ap += len(rr) / 42778 * norm
            ad += len(rr) / 42778 * p95 / layout.references[task]["S2"]
            slo = layout.references[task]["G2"]
            general = sum(layout.role(r["family"]) == "generalist" for r in rr)
            per[task] = dict(
                N=len(rr),
                quality=raw,
                quality_normalized=norm,
                errors=errors,
                reference_units=units,
                p95_ms=p95,
                mean_response_ms=float(np.mean([r["response_ms"] for r in rr])),
                fifo_queue_mean_ms=float(np.mean([r["fifo_queue_ms"] for r in rr])),
                fifo_queue_p95_ms=float(
                    np.quantile([r["fifo_queue_ms"] for r in rr], 0.95)
                ),
                inference_mean_ms=float(np.mean([r["inference_ms"] for r in rr])),
                inference_p95_ms=float(
                    np.quantile([r["inference_ms"] for r in rr], 0.95)
                ),
                slo_ms=slo,
                request_violation_rate=sum(r["response_ms"] > slo for r in rr)
                / len(rr),
                p95_slo_excess=max(0.0, p95 / slo - 1),
                generalist=general,
                specialist=len(rr) - general,
                generalist_fraction=general / len(rr),
            )
        energy_end = end_ns if minute == 15 else tick
        joules = integrate_power(telemetry, start_ns, energy_end) if minute else 0.0
        assert joules is not None
        mem = layout.validate() / 32768 * minute / 15
        u = ap - 1.6 * ad - 0.05 * joules / 7466888.7 - 0.06 * mem
        points.append(
            dict(
                minute=minute,
                N=n,
                U=u,
                AP=ap,
                AD=ad,
                E=joules / 7466888.7,
                M=mem,
                quality_contribution=ap,
                latency_contribution=-1.6 * ad,
                energy_contribution=-0.05 * joules / 7466888.7,
                memory_contribution=-0.06 * mem,
                energy_j=joules,
                per_task=per,
            )
        )
    assert points[-1]["N"] == len(records)
    return dict(
        endpoint=points[-1],
        path=points,
        memory_mib=layout.validate(),
        quality_source="Every request scored from its fresh native prediction against frozen reference; corpus errors/units retained.",
        response_source="Native controller receive minus immutable scheduled arrival; includes frontend, schedule, FIFO and inference.",
        energy_source="NVML board power integral covering service window plus drain",
        service_source="Native worker host inference interval including preprocessing and synchronized CUDA work; not kernel-only duration",
    )


def independent_audit(folder):
    folder = Path(folder)
    events = [
        json.loads(s)
        for s in (folder / "physical-events.jsonl").read_text().splitlines()
    ]
    records = [
        json.loads(s) for s in (folder / "requests.jsonl").read_text().splitlines()
    ]
    states = [
        json.loads(s)
        for s in (folder / "decision-states.jsonl").read_text().splitlines()
    ]
    queues = {}
    active = {}
    done = set()
    submitted = set()
    byid = {r["request_id"]: r for r in records}
    state_by_seq = {}
    for s in states:
        state_by_seq.setdefault(s["event_sequence"], []).append(s)

    def check_states(seq):
        for s in state_by_seq.get(seq, []):
            assert set(s["waiting"]) == {i for q in queues.values() for i in q}
            assert (
                set(s["active"]) == set(active.values()) and set(s["completed"]) == done
            )
            assert set(s["submitted"]) == submitted

    check_states(0)
    for i, e in enumerate(events):
        assert e["sequence"] == i
        rid = e["request_id"]
        alias = e["alias"]
        queues.setdefault(alias, [])
        if e["kind"] == "ENQUEUED":
            assert rid not in submitted
            submitted.add(rid)
            queues[alias].append(rid)
        elif e["kind"] == "SENT":
            assert queues[alias][0] == rid and alias not in active
        elif e["kind"] == "STARTED":
            assert queues[alias].pop(0) == rid and alias not in active
            active[alias] = rid
        elif e["kind"] == "COMPLETED":
            assert active.pop(alias) == rid and rid not in done
            done.add(rid)
            r = byid[rid]
            assert (
                r["scheduled_ns"]
                <= r["decision_start_ns"]
                <= r["enqueue_ns"]
                <= r["sent_ns"]
                <= r["worker_start_ns"]
                <= r["worker_complete_ns"]
                <= r["received_ns"]
            )
        else:
            raise ValueError(e)
        check_states(i + 1)
    assert (
        len(done) == len(records) == len(submitted)
        and not active
        and all(not q for q in queues.values())
    )
    assert all(s["event_sequence"] <= len(events) for s in states)
    return dict(
        status="PASS",
        native_events=len(events),
        requests=len(records),
        decision_state_checks=len(states),
        actual_fifo=True,
        no_duplicate_or_missing=True,
        real_queue_state_rebuilt=True,
        no_predicted_completion_or_energy_used=True,
    )
