"""Unchanged fluid WorkPrior, formal Q1 quality adapter only for eight tasks."""

from copy import copy
import numpy as np
from .workprior_base import WorkPrior as FourTaskPrior


class EightTaskPrior(FourTaskPrior):
    def __init__(self, domain, envelope, scene, quality):
        self.formal_quality = quality
        # Original initializer accepts errors/units. Supply the same pure-family
        # Q1 scalar in those coordinates for its template cost only. Exact mixed
        # routed quality below uses actual sufficient statistics, never averages BLEU.
        bridge = copy(quality)
        bridge.statistics = {
            t: {
                m: (
                    quality.statistics[t][m]
                    if t in ("text", "image", "ocr", "asr")
                    else dict(errors=1 - quality.raw_value(t, {m: 1}), units=1.0)
                )
                for tt, m in domain.edges
                if tt == t
            }
            for t in domain.tasks
        }
        super().__init__(domain, envelope, scene, bridge)

    def routed_quality(self, w):
        out = np.zeros(len(w))
        q = self.formal_quality
        for ti, t in enumerate(self.domain.tasks):
            ids = sorted(
                [i for i, (tt, m) in enumerate(self.edges) if tt == t],
                key=lambda i: self.edges[i][1],
            )
            keys = [(t, tuple(v)) for v in w[:, ids]]
            missing = list(dict.fromkeys(k for k in keys if k not in self.route_cache))
            rr = [r for r in self.rows if r["task"] == t]
            if missing:
                weights = np.array([k[1] for k in missing])
                credits = np.zeros_like(weights)
                live = weights > 0
                total = weights.sum(1)
                counts = np.zeros((len(missing), len(ids)), int)
                directions = (
                    {
                        target: np.zeros_like(counts)
                        for target in ["eng_Latn", "deu_Latn"]
                    }
                    if t == "translation"
                    else None
                )
                for r in rr:
                    credits += weights
                    selected = np.argmax(np.where(live, credits, -np.inf), axis=1)
                    credits[np.arange(len(missing)), selected] -= total
                    counts[np.arange(len(missing)), selected] += 1
                    if directions is not None:
                        directions[q.samples[t][r["profile_id"]]["tgt_lang"]][
                            np.arange(len(missing)), selected
                        ] += 1
                models = [self.edges[i][1] for i in ids]
                values = []
                lo, hi = self.config["quality_anchors"][t]
                for j in range(len(missing)):
                    freq = {m: int(n) for m, n in zip(models, counts[j]) if n}
                    dirs = (
                        {
                            target: {m: int(n) for m, n in zip(models, v[j]) if n}
                            for target, v in directions.items()
                        }
                        if directions is not None
                        else None
                    )
                    values.append((q.raw_value(t, freq, dirs) - lo) / (hi - lo))
                self.route_cache.update(zip(missing, values))
            out += self.beta[ti] * np.array([self.route_cache[k] for k in keys])
        return out


def WorkPrior(domain, envelope, scene, quality):
    return (FourTaskPrior if len(domain.tasks) == 4 else EightTaskPrior)(
        domain, envelope, scene, quality
    )
