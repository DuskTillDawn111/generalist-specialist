"""One independently initialized native15min comparison arm; no virtual replay."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from .native import ROOT, OUT, Group, definitions, read
from gsdeploy.profiling.locking import gpu_lease
from gsdeploy.profiling.telemetry import BoardMonitor
from gsdeploy.profiling.runner import save
from tools.unified_predictor_20261202.registry import verify as verify_v6
from gsdeploy.algorithms.gs_pgs.policy import Policy
from .live import Live
from .metrics import evaluate, independent_audit


def verify():
    assert (
        hashlib.sha256((OUT / "protocol.json").read_bytes()).hexdigest()
        == read(OUT / "protocol-receipt.json")["sha256"]
    )
    for container in [
        read(OUT / "protocol.json")["source_bindings"],
        read(OUT / "native-admission.json")["bindings"],
    ]:
        for p, h in container.items():
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, (
                "Seal mismatch",
                p,
            )
    freeze = read(OUT / "implementation-freeze.json")
    for p, h in freeze["bindings"].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, (
            "Implementation changed",
            p,
        )
    assert shutil.disk_usage(OUT).free > 2 * 1024**3
    return verify_v6()


def run(ds, method, repeat):
    os.sched_setaffinity(0, {3})
    label = f"{ds}-{method}-r{repeat}"
    folder = OUT / "services" / label
    assert not folder.exists(), ("Never overwrite/retry formal service", label)
    folder.mkdir(parents=True)
    save(folder / "seal-before.json", verify())
    result = dict(
        status="STARTED",
        dataset=ds,
        method=method,
        label=label,
        repeat=repeat,
        started_unix=time.time(),
        gpu_real=True,
    )
    save(folder / "result.json", result)
    save(
        folder / "resources-before.json",
        dict(
            affinity=sorted(os.sched_getaffinity(0)),
            loadavg=os.getloadavg(),
            free_bytes=shutil.disk_usage(OUT).free,
            cpu_stat=Path("/sys/fs/cgroup/cpu.stat").read_text(),
            worker_cpus=[
                5 + 2 * j
                for j in range(
                    sum(read(OUT / f"deployments/{ds}.json")["replicas"].values())
                )
            ],
        ),
    )
    monitor = BoardMonitor()
    group = Group(definitions(ds), folder / "workers")
    live = None
    decisions = []
    periodic = []
    audit_stream = None
    try:
        with gpu_lease():
            initial = monitor.sample()
            assert (
                initial
                and not initial["processes"]
                and initial["power_limit_watts"] == 450
            )
            monitor.start()
            result["gpu_uuid"] = monitor.nv.nvmlDeviceGetUUID(monitor.handle)
            result["loaded"] = group.load(monitor)
            samples = read(OUT / "samples.json")
            result["warm_resident"] = group.warmup(samples, monitor)
            # Fixed resident idle; no algorithm-specific thermal tuning.
            idle_start = time.perf_counter()
            while time.perf_counter() - idle_start < 60:
                group.check_board(monitor)
                time.sleep(0.25)
            ib = time.perf_counter_ns()
            policy = Policy(ds, method)
            result["initialization_ms"] = (time.perf_counter_ns() - ib) / 1e6
            result["initialization_scope"] = (
                "Before service time origin; all methods prepare the same route-only plan; measured separately."
            )
            start_ns = time.perf_counter_ns() + 200_000_000
            window_end = start_ns + 900_000_000_000
            live = Live(policy, group, samples, folder, start_ns)
            audit_stream = (folder / "decision-states.jsonl").open("x")

            def snapshot(kind, index):
                st, receipt = live.snapshot()
                receipt.update(kind=kind, index=index)
                audit_stream.write(json.dumps(receipt, ensure_ascii=False) + "\n")
                audit_stream.flush()
                return st, receipt

            index = 0
            last_check = 0
            while True:
                live.check()
                now = (time.perf_counter_ns() - start_ns) / 1e6
                due = policy.next_tick
                periodic_ready = (
                    method in ["Proteus-Fixed", "INFaaS-Resident"]
                    and due < 900000
                    and now >= due
                )
                next_arrival = (
                    policy.rows[index]["arrival_ms"]
                    if index < len(policy.rows)
                    else float("inf")
                )
                if periodic_ready:
                    begin = time.perf_counter_ns()
                    st, receipt = snapshot("periodic", len(periodic))
                    detail = policy.periodic(st, due)
                    if method == "Proteus-Fixed":
                        live.apply_route(st)
                    end = time.perf_counter_ns()
                    periodic.append(
                        dict(
                            tick_ms=due,
                            start_ns=begin,
                            end_ns=end,
                            wall_ms=(end - begin) / 1e6,
                            details=detail,
                        )
                    )
                    policy.next_tick += policy.period
                    continue
                with live.lock:
                    request_ready = (
                        index < len(policy.rows)
                        and policy.rows[index]["request_id"] in live.arrived
                    )
                if request_ready:
                    begin = time.perf_counter_ns()
                    st, receipt = snapshot("request", index)
                    alias, decision = policy.select(st, index)
                    decision_meta = dict(start_ns=begin)
                    enqueue = live.commit(st, policy.rows[index], alias, decision_meta)
                    decisions.append(
                        dict(
                            index=index,
                            request_id=policy.rows[index]["request_id"],
                            task=policy.rows[index]["task"],
                            family=st.aliases[alias],
                            alias=alias,
                            start_ns=begin,
                            end_ns=enqueue,
                            scheduling_ms=(enqueue - begin) / 1e6,
                            arrival_ms=policy.rows[index]["arrival_ms"],
                            frontend_wait_ms=(begin - start_ns) / 1e6
                            - policy.rows[index]["arrival_ms"],
                            scores=decision["scores"],
                            light_calls=decision["light_calls"],
                            full_calls=decision["full_calls"],
                            reference_action=decision.get("reference_action"),
                            path_means=decision.get("path_means"),
                            native_alias=decision.get("native_alias"),
                            residual_work=receipt["active_remaining"],
                        )
                    )
                    assert decision["full_calls"] == 0
                    index += 1
                    save(folder / "decisions.json", decisions)
                    continue
                if time.perf_counter_ns() - last_check > 5_000_000_000:
                    group.check_board(monitor)
                    verify_space = shutil.disk_usage(OUT).free
                    assert verify_space > 1024**3
                    with live.lock:
                        completed = len(live.records)
                    save(
                        folder / "progress.json",
                        dict(
                            dataset=ds,
                            method=method,
                            elapsed_s=now / 1000,
                            submitted=index,
                            completed=completed,
                            total=len(policy.rows),
                            gpu_memory_mib=monitor.samples[-1]["used_mib"],
                        ),
                    )
                    last_check = time.perf_counter_ns()
                with live.lock:
                    complete = len(live.records) == len(policy.rows)
                if (
                    index == len(policy.rows)
                    and complete
                    and time.perf_counter_ns() >= window_end
                ):
                    break
                # Resource/hang guard is execution failure, never silent truncation.
                if now > 900000 + 3600000:
                    raise RuntimeError(
                        "Native drain stalled for1h; stop, preserve all requests"
                    )
                time.sleep(0.001)
            end_ns = max(window_end, max(r["received_ns"] for r in live.records))
            snapshot("final", len(policy.rows))
            live.close()
            live = None
            monitor.sample()
            result.update(
                start_ns=start_ns,
                end_ns=end_ns,
                horizon_ms=900000,
                drain_ms=(end_ns - window_end) / 1e6,
            )
            save(folder / "periodic.json", periodic)
            if policy.infaas:
                save(folder / "infaas-decisions.json", policy.infaas.decisions)
                save(folder / "infaas-monitor.json", policy.infaas.monitor_events)
            result["scheduling_ms"] = sum(d["scheduling_ms"] for d in decisions)
            result["periodic_ms"] = sum(d["wall_ms"] for d in periodic)
            result["total_online_ms"] = result["scheduling_ms"] + result["periodic_ms"]
            result["full_predictions"] = sum(d["full_calls"] for d in decisions)
            result["light_calls"] = sum(d["light_calls"] for d in decisions)
            raw = [
                json.loads(line)
                for line in (folder / "requests.jsonl").read_text().splitlines()
            ]
            assert not monitor.errors
            result["metrics"] = evaluate(
                ds, raw, samples, monitor.samples, start_ns, end_ns
            )
            result["audit"] = independent_audit(folder)
            result.update(status="COMPLETE", finished_unix=time.time())
    except BaseException as exc:
        result.update(status="FAIL", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if live:
            live.close()
        if audit_stream:
            audit_stream.close()
        group.close()
        monitor.close()
        save(folder / "telemetry.json", monitor.samples)
        result["telemetry_errors"] = monitor.errors
        result["peak_board_mib"] = max(
            (s["used_mib"] for s in monitor.samples), default=0.0
        )
        save(folder / "result.json", result)
        save(
            folder / "resources-after.json",
            dict(
                loadavg=os.getloadavg(),
                free_bytes=shutil.disk_usage(OUT).free,
                cpu_stat=Path("/sys/fs/cgroup/cpu.stat").read_text(),
            ),
        )
        save(folder / "seal-after.json", verify())
    print("COMPLETE", label, result["metrics"]["endpoint"]["U"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
