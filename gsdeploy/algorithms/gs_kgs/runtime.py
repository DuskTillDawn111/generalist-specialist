"""One cold GS-KGS run. No historical metrics or caches are read."""

from .common import *
from .optimizer import optimize
from .initialization import initialize
from .telemetry import kgs_clocks
from .oracle import Oracle
from tools.pwas_non_enumerative_20261203.guards_repaired import guarded
import gzip, json, time, os, resource


def run_kgs(config, scene, seed, dest, max_evaluations=256, initial_input=None):
    H = []
    started = time.perf_counter()
    cpu = time.process_time()

    def record(row):
        H.append(row)
        with (dest / "progress.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        k: row[k]
                        for k in [
                            "evaluation_index",
                            "elapsed_seconds",
                            "U",
                            "eligible_G2",
                            "best_legal_U",
                            "source",
                        ]
                    }
                )
                + "\n"
            )

    def log(name, meta):
        with gzip.open(dest / name, "at", compresslevel=5) as f:
            f.write(json.dumps(meta, separators=(",", ":")) + "\n")

    with guarded() as guard, kgs_clocks() as clocks:
        initial = initialize(config, seed)
        # Optional byte-bound old initialization contains inputs only, never labels.
        if initial_input is not None:
            d = Domain(config)
            fixed = read(initial_input)["initial"]
            assert [identity(d, d.encode(c)) for c in initial["initial"]] == [
                identity(d, d.encode(c)) for c in fixed
            ]
            initial["initial"] = fixed
        write(dest / "initial.json", initial)
        offset = time.perf_counter() - started
        result = optimize(
            config,
            scene,
            initial["initial"],
            lambda d: Oracle(d, scene, dest),
            seed,
            on_record=record,
            on_global=lambda m: log("global-constructions.jsonl.gz", m),
            on_local=lambda m: log("local-operations.jsonl.gz", m),
            max_evaluations=max_evaluations,
            initial_generation_seconds=offset,
        )
        result.update(
            timings=dict(clocks),
            guard_audit=guard,
            initialization_actual_seconds=offset,
            elapsed_seconds=time.perf_counter() - started,
            cpu_seconds=time.process_time() - cpu,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        )
    result["initial_sha256"] = sha(dest / "initial.json")
    assert result["simulation_calls"] == max_evaluations
    assert len({r["identity"] for r in H}) == len(H)
    assert all(
        guard[k] == 0
        for k in [
            "full_deployment_enumeration_calls",
            "precomputed_deployment_list_reads",
            "old_domain_construction_calls",
        ]
    )
    return result
