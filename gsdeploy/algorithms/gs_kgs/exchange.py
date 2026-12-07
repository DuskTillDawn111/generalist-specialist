"""Resource-cover multiple-choice K-best DP; no deployment space iteration."""

import math, time


def cover_dp(
    groups,
    need_memory,
    need_replicas,
    all_tasks,
    K=3,
    quantum=256.0,
    state_cap=20000,
    transition_cap=200000,
):
    # Conservative flooring of released memory; ceiling demand never accepts
    # an optimistic rounded exchange. Exact component check follows rerouting.
    st = time.perf_counter()
    nm = math.ceil(max(0, need_memory) / quantum)
    nr = max(0, need_replicas)
    states = {(0, 0, 0): [(0.0, ())]}
    transitions = 0
    peak = 1
    paths_peak = 1
    truncated = False
    for model, options in groups:
        nxt = {}
        for (mem, rep, cov), paths in states.items():
            for opt in options:
                newkey = (
                    min(nm, mem + math.floor(opt["memory"] / quantum + 1e-12)),
                    min(nr, rep + opt["remove"]),
                    cov | opt["coverage"],
                )
                for cost, path in paths:
                    if transitions >= transition_cap:
                        truncated = True
                        break
                    transitions += 1
                    if newkey not in nxt and len(nxt) >= state_cap:
                        truncated = True
                        continue
                    bucket = nxt.setdefault(newkey, [])
                    bucket.append(
                        (cost + opt["cost"], path + ((model, opt["remove"]),))
                    )
                    bucket.sort(key=lambda z: (z[0], z[1]))
                    del bucket[K:]
                if transitions >= transition_cap:
                    break
            if transitions >= transition_cap:
                break
        states = nxt
        peak = max(peak, len(states))
        paths_peak = max(paths_peak, sum(len(v) for v in states.values()))
        if transitions >= transition_cap:
            break
    final = (
        states.get((nm, nr, all_tasks), [])
        if len(groups) == 0
        or (
            states and all(len(p) == len(groups) for v in states.values() for _, p in v)
        )
        else []
    )
    return final, dict(
        states_peak=peak,
        paths_peak=paths_peak,
        transitions=transitions,
        terminal_states=len(states),
        complete_paths=len(final),
        truncated=truncated,
        seconds=time.perf_counter() - st,
        selected_paths=[dict(additive_cost=c, removals=dict(p)) for c, p in final],
        memory_quantum_G=quantum / 1024.0,
    )
