"""Exact original bounded MILP/anchor initializer, with independent clocks."""

from .common import *
from .sampling import Sampler
import time


def initialize(config, seed):
    started = time.perf_counter()
    d = Domain(config)
    sampler = Sampler(d)
    rng = np.random.default_rng(seed)
    xs = []
    seen = set()
    anchors = list(sampler.anchors())
    rnd = 0
    for attempts in range(256):
        if len(xs) == 16:
            break
        if anchors:
            x = anchors.pop(0)
        else:
            x = sampler.sample(
                rng,
                distinct=True,
                role="specialist" if rnd == 0 else "mixed" if rnd == 1 else None,
            )
            rnd += 1
        key = identity(d, x)
        if key not in seen:
            seen.add(key)
            xs.append(d.decode(x))
    assert len(xs) == 16
    return dict(
        initial=xs,
        generation_seconds=time.perf_counter() - started,
        milps=sampler.calls,
    )
