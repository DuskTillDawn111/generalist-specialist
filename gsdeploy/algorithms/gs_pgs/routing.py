"""Frozen override: increment chosen-family RR; SWRR credits unchanged."""

from copy import deepcopy
import time


def assignments(state, future, action):
    start = time.perf_counter()
    router = deepcopy(state.router)
    rr = deepcopy(state.rr)
    trace = deepcopy(state.trace)
    current = None
    for j, raw in enumerate(future):
        family = (
            action if j == 0 else router.select(raw, dict(now_ms=raw["arrival_ms"]))
        )
        if family not in state.layout.legal[raw["task"]]:
            raise ValueError("Illegal family")
        aa = state.family_aliases[family]
        alias = aa[rr[family] % len(aa)]
        rr[family] += 1
        effective = max(state.now, raw["arrival_ms"])
        row = dict(raw, family=family, model=alias)
        if effective != raw["arrival_ms"]:
            row.update(
                arrival_ms=effective,
                original_arrival_ms=raw["arrival_ms"],
                enqueue_ms=effective,
            )
        if j == 0:
            current = row
        trace.append(row)
    return dict(
        trace=trace,
        current=current,
        credits=router.credits,
        rr=rr,
        seconds=time.perf_counter() - start,
    )


def reference_action(state, raw):
    return deepcopy(state.router).select(raw, dict(now_ms=raw["arrival_ms"]))
