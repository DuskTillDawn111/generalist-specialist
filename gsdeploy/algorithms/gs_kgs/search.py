"""Two-arm cold-start KGS / Random; no PWAS/PARC/qualification surrogate."""

from .common import *
from .global_search import Construct, global_pool
from .local import Physics
from .selection import choose
from .sampling import Sampler, GenerationFailure
import time, resource


def optimize(
    config,
    scene,
    initial,
    factory,
    seed,
    method,
    on_record=None,
    on_global=None,
    on_local=None,
    max_evaluations=256,
    initial_generation_seconds=0.0,
    structure_exploration=True,
    diversity=None,
):
    started = time.perf_counter() - initial_generation_seconds
    cpu = time.process_time()
    d = Domain(config)
    p = prior(d, scene)
    local = Physics(d, p)
    construct = Construct(
        d, p, diversity=(method == "GS-KGS-SD") if diversity is None else diversity
    )
    sampler = Sampler(d)
    rng = np.random.default_rng(seed + 700000)
    H = []
    seen = set()
    G = {}
    globals = []
    locals = []
    stop = "max_evaluations"
    fallbacks = 0
    refresh = 0
    oracle = factory(d)
    try:
        while len(H) < max_evaluations:
            info = {}
            x = None
            if len(H) < 16:
                x = d.encode(initial[len(H)])
                info["source"] = "common_initial"
                sampler.remember(x)
            else:
                j = len(H) - 16
                if j % 32 == 0:
                    fresh, meta = global_pool(
                        d, p, construct, H, rng, sampler, method == "GS-KGS-Random"
                    )
                    meta.update(
                        refresh=refresh,
                        evaluation_next=len(H) + 1,
                        construction_finished_seconds=time.perf_counter() - started,
                    )
                    refresh += 1
                    # Maintain bounded replacement online; never accumulate old pools.
                    for key in list(G):
                        if key in seen:
                            del G[key]
                    for key, v in fresh.items():
                        if key in seen or key in G:
                            continue
                        if len(G) >= 256:
                            worst = max(G, key=lambda k: (G[k]["cost"], k))
                            if (v["cost"], key) >= (G[worst]["cost"], worst):
                                continue
                            del G[worst]
                        G[key] = v
                    if on_global:
                        on_global(meta)
                    globals.append({k: v for k, v in meta.items() if k != "candidates"})
                occupied = {structure(d, h["candidate"]) for h in H}
                pool = {k: v for k, v in G.items() if k not in seen}
                if j < 4:
                    unseen = {
                        k: v
                        for k, v in pool.items()
                        if tuple(v["state"]) not in occupied
                    }
                    if unseen:
                        pool = unseen
                        info["screening"] = "new_structure"
                    else:
                        info["screening"] = (
                            "new_structure_exhausted_use_remaining_global"
                        )
                else:
                    candidates, meta = local.generate(H, seen, False)
                    meta.update(evaluation_next=len(H) + 1)
                    if on_local:
                        on_local(meta)
                    locals.append(
                        {
                            k: v
                            for k, v in meta.items()
                            if k not in ["candidates", "workprior_scores"]
                        }
                    )
                    for v in candidates:
                        key = identity(d, v["vector"])
                        if key not in pool:
                            pool[key] = v
                    assert len(candidates) <= 256 and len(pool) <= 512
                if pool:
                    key, selection = choose(
                        d, H, G, pool, len(H) + 1, structure_exploration
                    )
                    info.update(selection)
                    v = pool[key]
                    x = v["vector"]
                    info.update(
                        source=v.get("source", v.get("operation")),
                        prior_cost=v["cost"],
                        parent_evaluation=v.get("parent_evaluation"),
                        route_template=v.get("route_template"),
                        global_channel=v.get("channel"),
                        diversity_in_lineage=v.get("diversity_in_lineage"),
                        pool_size=len(pool),
                        global_pool_remaining=len(G),
                    )
                else:
                    for retry in range(8):
                        proposal = sampler.sample(rng)
                        fallbacks += 1
                        if identity(d, proposal) not in seen:
                            x = proposal
                            info.update(
                                source="nonenumerative_fallback",
                                fallback_attempt=retry + 1,
                            )
                            break
                    if x is None:
                        stop = "candidate_generation_failure: eight bounded implicit sampler proposals exhausted"
                        break
            x = d.encode(d.decode(x))
            ident = identity(d, x)
            if ident in seen:
                raise RuntimeError("Full evaluation duplicate forbidden")
            if not d.valid(x) or d.memory(d.decode(x)["replicas"]) > 32768:
                raise RuntimeError("Hard domain failed")
            seen.add(ident)
            G.pop(ident, None)
            r = oracle.evaluate(x)
            if r["status"] != "ok" or r.get("cache_hit") or not np.isfinite(r["U"]):
                raise RuntimeError("Incomplete full evaluation")
            r["qualification_cost"] = r["f"]
            prev = max((h["U"] for h in H if h["eligible_G2"]), default=None)
            info.setdefault(
                "selected_new_structure",
                structure(d, d.decode(x))
                not in {structure(d, h["candidate"]) for h in H},
            )
            r.update(
                vector=x.tolist(),
                identity=ident,
                source=info["source"],
                search=info,
                phase="initial" if len(H) < 16 else "search",
                elapsed_seconds=time.perf_counter() - started,
            )
            r["improves_incumbent"] = bool(
                r["eligible_G2"] and (prev is None or r["U"] > prev + 1e-10)
            )
            H.append(r)
            r["best_legal_U"] = max(
                (h["U"] for h in H if h["eligible_G2"]), default=None
            )
            if on_record:
                on_record(r)
    except GenerationFailure as e:
        stop = "candidate_generation_failure: " + str(e)
    best = max((r for r in H if r["eligible_G2"]), key=lambda r: r["U"], default=None)
    return dict(
        method=method,
        seed=seed,
        status="FOUND" if best else "NOT_FOUND",
        best=best,
        history=H,
        simulation_calls=oracle.calls,
        max_evaluations=max_evaluations,
        stop_reason=stop,
        elapsed_seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - cpu,
        global_refreshes=globals,
        local_rounds=locals,
        local_WorkPrior_seconds=local.total_seconds,
        local_WorkPrior_calls=local.total_calls,
        sampler_calls=sampler.calls,
        fallback_proposals=fallbacks,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        initial_generation_seconds=initial_generation_seconds,
    )
