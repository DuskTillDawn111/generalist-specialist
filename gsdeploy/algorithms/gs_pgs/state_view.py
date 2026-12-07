"""Decision-scoped read-only projection of existing v6 runtime state.
No prediction, state restoration, event hook, history cache or static index.
"""

from collections.abc import Mapping, Sequence
from types import MappingProxyType, FunctionType
from time import perf_counter

FIELDS = ("time_ms", "completed", "active", "energy_j")


class FrozenMap(Mapping):
    __slots__ = ("source", "check")

    def __init__(self, source, check):
        self.source = source
        self.check = check

    def __getitem__(self, key):
        self.check()
        return freeze(self.source[key], self.check)

    def __iter__(self):
        self.check()
        return iter(self.source)

    def __len__(self):
        self.check()
        return len(self.source)


class FrozenSeq(Sequence):
    __slots__ = ("source", "check")

    def __init__(self, source, check):
        self.source = source
        self.check = check

    def __getitem__(self, key):
        self.check()
        return freeze(self.source[key], self.check)

    def __len__(self):
        self.check()
        return len(self.source)


def freeze(value, check):
    if isinstance(value, dict):
        return FrozenMap(value, check)
    if isinstance(value, (list, tuple)):
        return FrozenSeq(value, check)
    return value


def token(state):
    return (
        state.revision,
        state.now,
        state.pointer,
        len(state.trace),
        id(state.finished),
        id(state.active),
        id(state.q),
        id(state.power_state),
        tuple(state.rr.items()),
        tuple(
            (k, tuple(v.items())) if isinstance(v, dict) else (k, v)
            for k, v in state.router.credits.items()
        ),
    )


class Path10StateView(Mapping):
    __slots__ = (
        "_state",
        "_token",
        "_open",
        "_energy",
        "_completed",
        "_active",
        "_full",
        "access",
        "fallback_public_calls",
        "fallback_public_ms",
    )

    def __init__(self, state):
        self._state = state
        self._token = token(state)
        self._open = True
        # Exactly the original v6 energy_j, including idle/continuous history.
        self._energy = state.energy_j()
        self._completed = FrozenSeq(state.finished, self._guard)
        self._active = FrozenMap(state.active, self._guard)
        self._full = None
        self.access = []
        self.fallback_public_calls = 0
        self.fallback_public_ms = 0.0

    @property
    def version(self):
        return self._token

    def _guard(self):
        s = self._state
        t = self._token
        if (
            not self._open
            or s.revision != t[0]
            or s.now != t[1]
            or len(s.trace) != t[3]
        ):
            raise RuntimeError("Expired view child")

    def check(self, state=None):
        if (
            not self._open
            or (state is not None and state is not self._state)
            or token(self._state) != self._token
        ):
            raise RuntimeError("Stale, closed or foreign Path10 state view")

    def __getitem__(self, key):
        self.check()
        self.access.append(key)
        if key == "time_ms":
            return self._state.now
        if key == "energy_j":
            return self._energy
        if key == "completed":
            return self._completed
        if key == "active":
            return self._active
        raise KeyError(key)

    def __iter__(self):
        self.check()
        return iter(FIELDS)

    def __len__(self):
        return len(FIELDS)

    def full_public(self):
        self.check()
        if self._full is None:
            t = perf_counter()
            self._full = self._state.public()
            self.fallback_public_ms += (perf_counter() - t) * 1000
            self.fallback_public_calls += 1
        return self._full

    def close(self):
        self._open = False

    def record(self):
        if token(self._state) != self._token:
            raise RuntimeError("State changed before diagnostic capture")
        return dict(
            version=list(self._token),
            time_ms=self._state.now,
            energy_j=self._energy,
            completed=[
                dict(
                    request_id=r["request_id"],
                    start_ms=r["start_ms"],
                    end_ms=r["end_ms"],
                )
                for r in self._state.finished
            ],
            active={
                a: dict(raw=dict(request_id=v["raw"]["request_id"]))
                for a, v in self._state.active.items()
            },
            normal_public_calls=0,
            fallback_public_calls=self.fallback_public_calls,
            fallback_public_ms=self.fallback_public_ms,
            event_maintenance_ms=0.0,
            cross_decision_cache=False,
            access=list(self.access),
        )


class SavedFieldView(Mapping):
    """Only saved-dict field/math evidence; never a native extraction benchmark."""

    def __init__(self, public):
        self.source = public
        self.access = []

    def __getitem__(self, key):
        self.access.append(key)
        return (
            freeze(self.source[key], lambda: None)
            if key in FIELDS
            else self.source[key]
        )

    def __iter__(self):
        return iter(FIELDS)

    def __len__(self):
        return len(FIELDS)

    def full_public(self):
        return self.source


def make_aggregator(FastAggregator):
    # Original bytecode and algebra; only the Original fallback input adapter.
    original = FastAggregator.__call__
    reference = original.__globals__["reference_aggregate"]

    def fallback(layout, cal, public):
        return reference(
            layout,
            cal,
            (
                public.full_public()
                if isinstance(public, (Path10StateView, SavedFieldView))
                else public
            ),
        )

    bound = FunctionType(
        original.__code__,
        dict(original.__globals__, reference_aggregate=fallback),
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    return type("ViewFastAggregator", (FastAggregator,), {"__call__": bound})
