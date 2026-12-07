"""Wallclock FIFO service; only native worker events change execution state."""

import copy
import json
import math
from collections import deque
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from gsdeploy.algorithms.gs_pgs.policy import Snapshot, light


class Live:
    def __init__(self, policy, group, samples, folder, start_ns):
        self.policy, self.group, self.folder, self.start_ns = (
            policy,
            group,
            Path(folder),
            start_ns,
        )
        self.s = policy.state
        self.samples = {(s["task"], s["id"]): s for s in samples}
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.error = None
        self.inflight = {}
        self.records = []
        self.events = []
        self.starts = {}
        self.results = {}
        self.arrived = {}
        self.arrival_pointer = 0
        self.arrivallog = (self.folder / "arrivals.jsonl").open("x")
        self.log = (self.folder / "physical-events.jsonl").open("x")
        self.resultlog = (self.folder / "requests.jsonl").open("x")
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def stamp(self):
        return (time.perf_counter_ns() - self.start_ns) / 1e6

    def event(self, kind, **kw):
        v = dict(
            sequence=len(self.events),
            kind=kind,
            observed_ns=time.perf_counter_ns(),
            **kw,
        )
        self.events.append(v)
        self.log.write(json.dumps(v, ensure_ascii=False) + "\n")
        self.log.flush()

    def loop(self):
        try:
            while not self.stop.is_set():
                with self.lock:
                    while self.arrival_pointer < len(self.policy.rows):
                        raw = self.policy.rows[self.arrival_pointer]
                        scheduled = self.start_ns + round(raw["arrival_ms"] * 1e6)
                        ingress = time.perf_counter_ns()
                        if ingress < scheduled:
                            break
                        arrival = dict(
                            request_id=raw["request_id"],
                            task=raw["task"],
                            profile_id=raw["profile_id"],
                            scheduled_ns=scheduled,
                            ingress_ns=ingress,
                            ingress_lag_ms=(ingress - scheduled) / 1e6,
                        )
                        self.arrived[raw["request_id"]] = arrival
                        self.arrivallog.write(json.dumps(arrival) + "\n")
                        self.arrivallog.flush()
                        self.arrival_pointer += 1
                    for alias, c in self.group.connections.items():
                        while c.poll():
                            msg = c.recv()
                            received = time.perf_counter_ns()
                            rid = msg.get("request_id")
                            assert (
                                alias in self.inflight
                                and self.inflight[alias]["request_id"] == rid
                            ), ("Unexpected native event", alias, msg)
                            raw = self.inflight[alias]
                            if msg["status"] == "STARTED":
                                assert alias not in self.s.active
                                assert self.s.q[alias][0]["request_id"] == rid
                                self.s.q[alias].popleft()
                                st = (
                                    msg["worker_start_notice_ns"] - self.start_ns
                                ) / 1e6
                                gap = max(
                                    0.0, st - self.s.replica_last_end.get(alias, -1e12)
                                )
                                cat = self.s.cats[raw["family"], raw["task"]]
                                native = self.s.model["service"]["profiles"][
                                    "|".join(
                                        (raw["family"], raw["task"], raw["profile_id"])
                                    )
                                ]["native_ms"]
                                work = native * (
                                    1
                                    + self.s.model["idle_gap_service"]["alpha"][cat]
                                    * (
                                        -math.expm1(
                                            -gap
                                            / self.s.model["idle_gap_service"][
                                                "tau_ms"
                                            ][cat]
                                        )
                                    )
                                )
                                self.s.active[alias] = dict(
                                    raw=raw,
                                    cat=cat,
                                    solo=native,
                                    start=st,
                                    remaining=work,
                                    initial_work=work,
                                    high_overlap=False,
                                )
                                self.starts[rid] = st
                                self.event(
                                    "STARTED",
                                    alias=alias,
                                    request_id=rid,
                                    worker_start_notice_ns=msg[
                                        "worker_start_notice_ns"
                                    ],
                                )
                            elif msg["status"] == "RESULT":
                                assert msg["success"] and not msg.get("truncated"), (
                                    "Native inference failed/truncated",
                                    msg,
                                )
                                assert (
                                    alias in self.s.active
                                    and self.s.active[alias]["raw"]["request_id"] == rid
                                )
                                self.s.active.pop(alias)
                                self.inflight.pop(alias)
                                st = (msg["worker_start_ns"] - self.start_ns) / 1e6
                                en = (msg["worker_complete_ns"] - self.start_ns) / 1e6
                                recv = (received - self.start_ns) / 1e6
                                row = dict(
                                    raw,
                                    start_ms=st,
                                    end_ms=en,
                                    received_ms=recv,
                                    response_ms=recv - raw["original_arrival_ms"],
                                    queue_ms=st - raw["enqueue_ms"],
                                    service_ms=en - st,
                                    worker_complete_ns=msg["worker_complete_ns"],
                                    worker_start_ns=msg["worker_start_ns"],
                                )
                                assert row["queue_ms"] >= 0 and en >= st
                                self.s.finished.append(row)
                                self.s.replica_last_end[alias] = en
                                self.results[rid] = row
                                record = dict(raw, **msg)
                                record.update(
                                    alias=alias,
                                    scheduled_ns=self.start_ns
                                    + round(raw["original_arrival_ms"] * 1e6),
                                    sent_ns=raw["sent_ns"],
                                    received_ns=received,
                                    enqueue_ns=raw["enqueue_ns"],
                                    response_ms=row["response_ms"],
                                    fifo_queue_ms=row["queue_ms"],
                                    inference_ms=row["service_ms"],
                                )
                                self.records.append(record)
                                self.resultlog.write(
                                    json.dumps(record, ensure_ascii=False) + "\n"
                                )
                                self.resultlog.flush()
                                self.event(
                                    "COMPLETED",
                                    alias=alias,
                                    request_id=rid,
                                    worker_start_ns=msg["worker_start_ns"],
                                    worker_complete_ns=msg["worker_complete_ns"],
                                    received_ns=received,
                                )
                            else:
                                raise RuntimeError("Native worker failure: " + str(msg))
                            self.s.revision += 1
                    # A separate I/O thread keeps every replica draining its FIFO
                    # during main-thread selection and periodic optimization.
                    for alias, q in self.s.q.items():
                        if q and alias not in self.inflight:
                            raw = q[0]
                            raw["sent_ns"] = time.perf_counter_ns()
                            self.inflight[alias] = raw
                            self.group.connections[alias].send(
                                dict(
                                    command="INFER",
                                    request_id=raw["request_id"],
                                    sample=self.samples[raw["task"], raw["profile_id"]],
                                )
                            )
                            self.event(
                                "SENT",
                                alias=alias,
                                request_id=raw["request_id"],
                                sent_ns=raw["sent_ns"],
                            )
                    if any(p.poll() is not None for p in self.group.processes.values()):
                        raise RuntimeError("Native worker exited")
                self.stop.wait(0.001)
        except BaseException as exc:
            import traceback

            self.error = (repr(exc), traceback.format_exc())
            self.stop.set()

    def check(self):
        if self.error:
            raise RuntimeError(str(self.error))

    def snapshot(self):
        self.check()
        with self.lock:
            s = object.__new__(Snapshot)
            # Shared immutable science, independent decision-scoped live fields.
            for k, v in self.s.__dict__.items():
                setattr(
                    s,
                    k,
                    (
                        v
                        if k in ["layout", "model", "tasks", "cats"]
                        else copy.deepcopy(v)
                    ),
                )
            s.now = self.stamp()
            s.pointer = len(s.trace)
            intervals = [
                (r["start_ms"], r["end_ms"], r["model"], s.cats[r["family"], r["task"]])
                for r in s.finished
            ]
            intervals += [
                (a["start"], s.now, alias, a["cat"]) for alias, a in s.active.items()
            ]
            proxy = SimpleNamespace(model=s.model, state=s, rate_cache={})
            for alias, a in s.active.items():
                bounds = sorted(
                    {
                        a["start"],
                        s.now,
                        *[
                            x
                            for st, en, aa, c in intervals
                            for x in [st, en]
                            if a["start"] < x < s.now
                        ],
                    }
                )
                consumed = 0.0
                high = False
                for lo, hi in zip(bounds, bounds[1:]):
                    mid = (lo + hi) * 0.5
                    peers = [
                        c
                        for st, en, aa, c in intervals
                        if aa != alias and st <= mid < en
                    ]
                    high = (
                        high
                        or len(peers) + 1
                        >= s.model["high_overlap_correction"]["minimum_active"]
                    )
                    consumed += (hi - lo) * light.Light.rate(
                        proxy, a["cat"], peers, high
                    )
                # Native work progress is not exposed by the inference APIs.
                # This is solely the original v6 internal residual-work estimate.
                # True completion is ALWAYS the real RESULT event, even if this
                # estimated budget has reached zero; no virtual request completes.
                a["remaining"] = max(0.0, a["initial_work"] - consumed)
                a["high_overlap"] = high
            waiting = [r["request_id"] for q in s.q.values() for r in q]
            active = [a["raw"]["request_id"] for a in s.active.values()]
            done = [r["request_id"] for r in s.finished]
            assert (
                len(waiting + active + done)
                == len(set(waiting + active + done))
                == len(s.trace)
            )
            assert set(waiting + active + done) == {r["request_id"] for r in s.trace}
            receipt = dict(
                time_ms=s.now,
                event_sequence=len(self.events),
                waiting=waiting,
                active=active,
                completed=done,
                submitted=[r["request_id"] for r in s.trace],
                rr=dict(s.rr),
                routing=copy.deepcopy(s.router.routing),
                remaining_source="Frozen v6 work-rate integration over observed native active intervals; not measured future service",
                active_remaining={a: v["remaining"] for a, v in s.active.items()},
            )
            return s, receipt

    def commit(self, snapshot, raw, alias, decision):
        self.check()
        with self.lock:
            family = self.s.aliases[alias]
            self.s.router = copy.deepcopy(snapshot.router)
            self.s.rr[family] += 1
            self.s.revision += 1
            enqueue = time.perf_counter_ns()
            at = (enqueue - self.start_ns) / 1e6
            record = dict(
                raw,
                family=family,
                model=alias,
                original_arrival_ms=raw["arrival_ms"],
                arrival_ms=at,
                enqueue_ms=at,
                enqueue_ns=enqueue,
                decision_start_ns=decision["start_ns"],
                decision_end_ns=enqueue,
            )
            assert not any(r["request_id"] == raw["request_id"] for r in self.s.trace)
            assert raw["request_id"] in self.arrived
            record.update(ingress_ns=self.arrived[raw["request_id"]]["ingress_ns"])
            self.s.trace.append(record)
            self.s.q[alias].append(record)
            self.event(
                "ENQUEUED",
                request_id=raw["request_id"],
                alias=alias,
                enqueue_ns=enqueue,
            )
            if self.policy.infaas:
                self.policy.infaas.enqueue(raw, alias, at)
            return enqueue

    def apply_route(self, snapshot):
        with self.lock:
            self.s.router = copy.deepcopy(snapshot.router)
            self.s.revision += 1

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        self.log.close()
        self.resultlog.close()
        self.arrivallog.close()
