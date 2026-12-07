"""Prototype exact boundary observation fix; NOT used by stopped sealed runs.
The sole change relocates the pause check after original zero-time arrival,
FIFO activation and rate/state housekeeping. No dt, work, rate, gap, completion
or power equation is changed. Time and routing credits are never advanced.
"""

from .common import *
import ctypes as ct, subprocess
from functools import lru_cache
from types import FunctionType
from tools.unified_scheduler_20261203 import physics as frozen
from tools.unified_scheduler_20261203.state import NativeRuntime


def bind(fn):
    out = FunctionType(
        fn.__code__,
        dict(fn.__globals__, library=library),
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    out.__kwdefaults__ = fn.__kwdefaults__
    return out


def generated_source():
    original = frozen.generated_source()
    guard = "        if(now>=boundary)break;"
    anchor = "        double next=pointer<N?arrival[pointer]:std::numeric_limits<double>::infinity();"
    assert original.count(guard) == original.count(anchor) == 1
    fixed = original.replace(guard + "\n", "", 1).replace(
        anchor, guard + "\n" + anchor, 1
    )
    reverse = fixed.replace(guard + "\n" + anchor, anchor, 1).replace(
        "    while(pointer<N || !active.empty() || finished<N) {",
        "    while(pointer<N || !active.empty() || finished<N) {\n" + guard,
        1,
    )
    assert reverse == original, "Reverse interface edit must restore identical bytes"
    return fixed, dict(
        original_generated_sha256=hashlib.sha256(original.encode()).hexdigest(),
        fixed_generated_sha256=hashlib.sha256(fixed.encode()).hexdigest(),
        reversible_source_identical=True,
        change="relocate control pause after zero-duration arrival/FIFO/rate housekeeping",
        time_step_or_physics_equations_changed=False,
    )


@lru_cache(None)
def library():
    payload, receipt = generated_source()
    build = OUT / "correctness_tests/boundary-build"
    build.mkdir(parents=True, exist_ok=True)
    source = build / "boundary-runtime.cpp"
    target = build / "boundary-runtime.so"
    source.write_text(payload)
    subprocess.run(
        [
            "g++",
            "-O3",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-std=c++17",
            str(source),
            "-o",
            str(target),
        ],
        check=True,
    )
    lib = ct.CDLL(str(target))
    old = frozen.library()
    for name in [
        "online_events",
        "online_new",
        "online_clone",
        "online_delete",
        "online_segments",
        "online_public",
    ]:
        fn = getattr(lib, name)
        reference = getattr(old, name)
        fn.argtypes = reference.argtypes
        fn.restype = reference.restype
    write(build / "source-receipt.json", receipt)
    return lib


class BoundaryClock(frozen.Clock):
    def __init__(self, *a, **k):
        return bind(frozen.Clock.__init__)(self, *a, **k)

    def clone(self):
        return bind(frozen.Clock.clone)(self)

    def advance(self, *a, **k):
        return bind(frozen.Clock.advance)(self, *a, **k)

    def __del__(self):
        return bind(frozen.Clock.__del__)(self)


class BoundaryRuntime(NativeRuntime):
    def __init__(self, *a, **k):
        fn = NativeRuntime.__init__
        bound = FunctionType(
            fn.__code__,
            dict(fn.__globals__, Clock=BoundaryClock),
            fn.__name__,
            fn.__defaults__,
            fn.__closure__,
        )
        return bound(self, *a, **k)
