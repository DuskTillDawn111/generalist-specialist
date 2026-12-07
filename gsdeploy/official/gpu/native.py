"""Reuse NativeGroup's load/IPC/cleanup with the declared32GiB actual guard."""

import copy
import json
from pathlib import Path
import sys
import time
import tempfile

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "gsdeploy_gpu_temporal_repeats_20261206"

from gsdeploy.profiling.multiworker import NativeGroup
from gsdeploy.profiling.runner import save


def read(p):
    return json.loads(Path(p).read_text())


def definitions(ds):
    p = read(OUT / "protocol.json")
    dep = read(OUT / f"deployments/{ds}.json")
    defs = read(OUT / "native-admission.json")["definitions"]
    result = {
        f"{m}__r{i}": copy.deepcopy(defs[m])
        for m, n in sorted(dep["replicas"].items())
        for i in range(n)
    }
    for j, d in enumerate(result.values()):
        d["env"]["GSDEPLOY_WORKER_CPU"] = str(5 + 2 * j)
    return result


class Group(NativeGroup):
    def __init__(self, defs, output):
        super().__init__(defs, output, OUT / "scripts/worker.py")
        self.socket_root.cleanup()
        self.socket_root = tempfile.TemporaryDirectory(
            prefix="gs-", dir="/root/autodl-tmp"
        )
        self.notices = []

    def check_board(self, monitor):
        sample = super().check_board(monitor)
        if sample["used_mib"] > 32768:
            raise RuntimeError(
                "Measured board memory exceeds32GiB: " + str(sample["used_mib"])
            )
        return sample

    def receive(self, name, timeout=600):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            r = super().receive(name, timeout=max(0.01, deadline - time.monotonic()))
            if r.get("status") == "STARTED":
                self.notices.append(dict(alias=name, **r))
                continue
            return r
        raise TimeoutError(name)


def smoke(ds):
    from gsdeploy.profiling.locking import gpu_lease
    from gsdeploy.profiling.telemetry import BoardMonitor

    folder = OUT / f"smoke/{ds}-native4"
    assert not folder.exists(), "Never overwrite a native attempt"
    folder.mkdir(parents=True)
    monitor = BoardMonitor()
    group = Group(definitions(ds), folder / "workers")
    result = dict(dataset=ds, status="STARTED")
    try:
        with gpu_lease():
            first = monitor.sample()
            assert (
                first and not first["processes"] and first["power_limit_watts"] == 450
            )
            monitor.start()
            result["loaded"] = group.load(monitor)
            samples = read(OUT / "samples.json")
            result["warm_resident"] = group.warmup(samples, monitor)
            # One simultaneous inference on every replica; no new performance fit.
            selected = {}
            for alias, d in group.definitions.items():
                task = d["tasks"][-1]
                sample = next(s for s in samples if s["task"] == task)
                selected[alias] = sample
                group.connections[alias].send(
                    dict(
                        command="INFER", sample=sample, request_id="concurrent-" + alias
                    )
                )
            outputs = []
            from gsdeploy.tasks import score_result

            for alias, sample in selected.items():
                r = group.receive(alias)
                assert (
                    r["status"] == "RESULT" and r["success"] and not r.get("truncated")
                )
                score = score_result(sample, r)
                outputs.append(dict(alias=alias, score=score, **r))
            save(folder / "concurrent.json", outputs)
            result.update(
                status="PASS",
                native_requests=len(group.notices),
                start_notices=group.notices,
                final_memory=group.check_board(monitor),
                quality_scored_from_native_outputs=True,
            )
    except BaseException as exc:
        import traceback

        result.update(status="FAIL", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        group.close()
        monitor.close()
        save(folder / "telemetry.json", monitor.samples)
        result["telemetry_errors"] = monitor.errors
        save(folder / "result.json", result)


if __name__ == "__main__":
    smoke(sys.argv[1])
