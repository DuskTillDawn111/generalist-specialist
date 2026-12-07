"""Only supply a retained family suffix/reference to the unchanged FastLight."""

from .calendar import FastLight
from .common import *


class RetainedLight(FastLight):
    def __init__(self, state, future, plan):
        super().__init__(state, future)
        i = len(state.trace)
        assert len(plan) == i + len(future)
        self.reference_action = plan[i]
        assert self.reference_action in self.legal
        self.families = [None] + list(plan[i + 1 :])
        self.final_credits = deepcopy(state.router.credits)


def choose(state, future, plan):
    legal = state.layout.legal[future[0]["task"]]
    if len(legal) == 1:
        return dict(
            selected=legal[0],
            scores={legal[0]: 0.0},
            direct={},
            external={},
            full_calls=0,
            light_calls=0,
            singleton=True,
        )
    d = RetainedLight(state, future, plan).decide(externality=True, details=False)
    old = plan[len(state.trace)]
    best = max(d["scores"].values())
    d["selected"] = (
        old
        if d["scores"][old] >= best - EPS
        else max(legal, key=lambda m: (d["scores"][m], -list(legal).index(m)))
    )
    return d
