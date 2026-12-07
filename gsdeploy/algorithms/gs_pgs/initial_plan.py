"""Route-only initialization from an independent zero-credit Static router."""

from .common import *
from .boundary_runtime import BoundaryRuntime


def construct(layout, routing, rows):
    start = time.perf_counter()
    cpu = time.process_time()
    s = BoundaryRuntime(layout, routing)
    families = []
    aliases = []
    events = []
    for i, raw in enumerate(rows):
        before = deepcopy(s.router.credits)
        rr = s.rr.copy()
        m = s.router.select(raw, dict(now_ms=raw["arrival_ms"]))
        aa = s.family_aliases[m]
        a = aa[s.rr[m] % len(aa)]
        s.rr[m] += 1
        families.append(m)
        aliases.append(a)
        events.append(
            dict(
                index=i,
                request_id=raw["request_id"],
                arrival_ms=raw["arrival_ms"],
                family=m,
                alias=a,
                credits_before=before,
                credits_after=deepcopy(s.router.credits),
                rr_before=rr,
                rr_after=s.rr.copy(),
            )
        )
    seconds = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu
    data = dict(
        families=families,
        aliases=aliases,
        events=events,
        request_ids=[r["request_id"] for r in rows],
    )
    data.update(
        build_wall_ms=seconds * 1000,
        build_cpu_ms=cpu_seconds * 1000,
        encoded_plan_bytes=len(json.dumps(families, separators=(",", ":")).encode()),
        python_family_plan_storage_bytes=sys.getsizeof(families)
        + sum(sys.getsizeof(x) for x in set(families)),
        full_predictions=0,
        initialization="original Static SWRR, independent zero-credit state; original RR",
    )
    return data
