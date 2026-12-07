"""Selection by actual replica identity, not source labels."""

from .common import *
import time


def choose(d, H, G, pool, evaluation, enabled=True):
    st = time.perf_counter()
    occupied = {structure(d, h["candidate"]) for h in H}
    new = {
        k: v
        for k, v in pool.items()
        if structure(d, d.decode(v["vector"])) not in occupied
    }
    globalnew = {k: v for k, v in G.items() if k in new}
    reserved = bool(enabled and evaluation >= 21 and (evaluation - 21) % 4 == 0)
    reason = "free"
    options = pool
    if reserved:
        if globalnew:
            options = globalnew
            reason = "reserved_global_new_structure"
        elif new:
            options = new
            reason = "reserved_local_new_structure"
        else:
            reason = "reserved_no_new_structure_free"
    # Taking the minimum among all new templates equals minimum perstructure
    # representative then minimum representative, with same identity tie-break.
    key = min(options, key=lambda k: (options[k]["cost"], k)) if options else None
    return key, dict(
        structure_opportunity=reserved,
        selection_reason=reason,
        new_structure_candidates=len(new),
        global_new_candidates=len(globalnew),
        selected_new_structure=bool(key in new),
        selected_global_new_structure=bool(key in globalnew),
        classification_selection_seconds=time.perf_counter() - st,
    )
