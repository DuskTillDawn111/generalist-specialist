"""Formal Q1 task-specific statistics, including direction-wise corpus BLEU."""

from collections import Counter
from functools import lru_cache
import numpy as np
from tools.gs_pwas_20261203.common import Quality as FourTaskQuality, ROOT, read


class Quality(FourTaskQuality):
    def __init__(self, domain, scene):
        self.samples = (
            read(ROOT / "artifacts/strict-pool-maf-20261128/samples.json")
            if len(domain.tasks) > 4
            else None
        )
        super().__init__(domain, scene)

    def raw_value(self, t, frequency, directions=None):
        st = self.statistics[t]
        if t in ("text", "image", "ocr", "asr"):
            return 1 - sum(n * st[m]["errors"] for m, n in frequency.items()) / sum(
                n * st[m]["units"] for m, n in frequency.items()
            )
        if t == "translation":
            from tools.translation_stats_20261125.metrics import metrics

            bleu, _ = metrics()
            values = []
            for target in ["eng_Latn", "deu_Latn"]:
                counts = directions[target] if directions is not None else frequency
                if not sum(counts.values()):
                    continue
                totals = np.sum(
                    [count * np.array(st[m][target][0]) for m, count in counts.items()],
                    axis=0,
                ).tolist()
                totals = [
                    float(round(x)) if abs(x - round(x)) < 1e-8 else x for x in totals
                ]
                values.append(bleu._compute_score_from_stats(totals).score)
            if not values:
                raise ValueError("No supported translation direction")
            return float(np.mean(values))
        return sum(n * st[m]["value"] for m, n in frequency.items()) / sum(
            frequency.values()
        )

    def family(self, t, m):
        raw = self.raw_value(t, {m: 1})
        lo, hi = self.domain.config["quality_anchors"][t]
        return (raw - lo) / (hi - lo)

    def actual(self, trace):
        if len(self.domain.tasks) == 4:
            return super().actual(trace)
        raw = {}
        normalized = {}
        counts = Counter(r["task"] for r in trace)
        for t in self.domain.tasks:
            rr = [r for r in trace if r["task"] == t]
            freq = Counter(r["family"] for r in rr)
            dirs = None
            if t == "translation":
                dirs = {
                    target: Counter(
                        r["family"]
                        for r in rr
                        if self.samples[t][r["profile_id"]]["tgt_lang"] == target
                    )
                    for target in ["eng_Latn", "deu_Latn"]
                }
            raw[t] = self.raw_value(t, freq, dirs)
            lo, hi = self.domain.config["quality_anchors"][t]
            normalized[t] = (raw[t] - lo) / (hi - lo)
        return dict(
            P=sum(counts[t] / len(trace) * normalized[t] for t in counts),
            raw=raw,
            normalized=normalized,
            requests=dict(counts),
        )
