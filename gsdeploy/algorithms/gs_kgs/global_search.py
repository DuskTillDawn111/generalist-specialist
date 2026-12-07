"""Unchanged partial value; SD only replaces bounded path retention."""

from .common import *
from .knapsack import Construct as OriginalConstruct, global_pool as original_pool
import time, math
from collections import Counter, defaultdict


class Construct(OriginalConstruct):
    def __init__(self, d, p, diversity=False):
        super().__init__(d, p)
        self.diversity = diversity
        self.group_time = 0.0
        self.group_calls = 0

    def morph(self, path):
        st = time.perf_counter()
        state = path["state"]
        gc = gr = sc = 0
        for i, m in enumerate(self.d.models):
            if state[i]:
                if self.d.config["models"][m]["role"] == "generalist":
                    gc += 1
                    gr += state[i]
                else:
                    sc |= self.cover[i]
        result = (gc, gr, sc, int(path["memory"] // 4096))
        self.group_time += time.perf_counter() - st
        self.group_calls += 1
        return result

    def choose(self, paths, limit=128):
        """Input is this single layer's ≤512 extensions or ≤256 completed paths."""
        assert len(paths) <= 512
        st = time.perf_counter()
        states = {}
        duplicates = 0
        prunedK = 0
        for path in paths:
            key = (path["bucket"], path["replicas"], path["coverage"])
            bucket = states.setdefault(key, [])
            if any(p["state"] == path["state"] for p in bucket):
                duplicates += 1
                continue
            bucket.append(path)
            bucket.sort(key=self.rank)
            if len(bucket) > 3:
                bucket.pop()
                prunedK += 1
            assert len(bucket) <= 3
        survivors = sorted([p for b in states.values() for p in b], key=self.rank)
        elite = survivors[: limit // 2]
        remaining = survivors[limit // 2 :]
        groups = defaultdict(list)
        tg = time.perf_counter()
        eg = {self.morph(p) for p in elite}
        for p in remaining:
            groups[self.morph(p)].append(p)
        order = sorted(groups, key=lambda g: (self.rank(groups[g][0]), g))
        groupseconds = time.perf_counter() - tg
        chosen = []
        quota = limit - len(elite)
        # First representatives of groups absent in elite, then deterministic rounds.
        for g in order:
            if g not in eg and len(chosen) < quota:
                chosen.append(groups[g].pop(0))
        while len(chosen) < quota:
            changed = False
            for g in order:
                if groups[g] and len(chosen) < quota:
                    chosen.append(groups[g].pop(0))
                    changed = True
            if not changed:
                break
        out = []
        for ch, ps in [("elite", elite), ("diversity", chosen)]:
            for p in ps:
                out.append(
                    dict(
                        p,
                        channel=ch,
                        diversity_in_lineage=p.get("diversity_in_lineage", False)
                        or ch == "diversity",
                    )
                )
        assert len(out) <= limit and len({p["state"] for p in out}) == len(out)
        kc = Counter((p["bucket"], p["replicas"], p["coverage"]) for p in out)
        assert max(kc.values(), default=0) <= 3
        meta = dict(
            input_paths=len(paths),
            state_K_survivors=len(survivors),
            state_K_pruned=prunedK,
            duplicate_paths=duplicates,
            elite=len(elite),
            diversity=len(chosen),
            groups_before=len({self.morph(p) for p in survivors}),
            elite_groups=[list(g) for g in sorted(eg)],
            diversity_groups=[list(g) for g in sorted({self.morph(p) for p in chosen})],
            groups_after=len({self.morph(p) for p in out}),
            grouping_seconds=groupseconds,
            selection_seconds=time.perf_counter() - st,
            max_K=max(kc.values(), default=0),
        )
        return out, meta

    def build(self, risk=None):
        if not self.diversity:
            return super().build(risk)
        st = time.perf_counter()
        oldcalls = self.capacity_calls
        oldtime = self.capacity_seconds
        oldgroup = self.group_time
        oldgroupcalls = self.group_calls
        logs = []
        total = 0
        completed = []
        max_temp = 0
        for oi, order in enumerate(self.orders()):
            empty = tuple(0 for _ in self.d.models)
            pool = [
                dict(
                    state=empty,
                    bucket=0,
                    replicas=0,
                    coverage=0,
                    memory=0.0,
                    v=self.capacity(empty, risk),
                    diversity_in_lineage=False,
                )
            ]
            suffix = [0] * (len(order) + 1)
            layers = []
            for i in range(len(order) - 1, -1, -1):
                suffix[i] = suffix[i + 1] | self.cover[order[i]]
            for depth, mi in enumerate(order):
                extensions = []
                counts = Counter()
                before = len(pool)
                for path in pool:
                    for n in (0, 1, 2, 3):
                        counts["extensions"] += 1
                        total += 1
                        assert counts["extensions"] <= 512
                        mem = path["memory"] + n * self.mem[mi]
                        b = path["replicas"] + n
                        c = path["bucket"] + math.ceil(n * self.mem[mi] / 256.0 - 1e-12)
                        cov = path["coverage"] | (self.cover[mi] if n else 0)
                        if mem > 32768 + 1e-8 or b > 12 or c > 128:
                            counts["resource_prune"] += 1
                            continue
                        if cov | suffix[depth + 1] != self.all:
                            counts["safe_coverage_prune"] += 1
                            continue
                        state = list(path["state"])
                        state[mi] = n
                        state = tuple(state)
                        extensions.append(
                            dict(
                                state=state,
                                bucket=c,
                                replicas=b,
                                coverage=cov,
                                memory=mem,
                                v=self.capacity(state, risk),
                                diversity_in_lineage=path.get(
                                    "diversity_in_lineage", False
                                ),
                            )
                        )
                        assert len(extensions) <= 512
                max_temp = max(max_temp, len(extensions))
                pool, selection = self.choose(extensions, 128)
                live = len(pool)
                assert live <= 128
                layers.append(
                    dict(
                        depth=depth + 1,
                        model=self.d.models[mi],
                        previous_live=before,
                        live_paths=live,
                        temporary_extensions=len(extensions),
                        dp_states=len(
                            {(p["bucket"], p["replicas"], p["coverage"]) for p in pool}
                        ),
                        max_per_state=selection["max_K"],
                        counts=dict(counts),
                        selection=selection,
                        retained=[
                            dict(
                                state=p["state"],
                                memory_G=p["memory"] / 1024,
                                bucket=p["bucket"],
                                replicas=p["replicas"],
                                coverage=p["coverage"],
                                residual=p["v"]["residual"].tolist(),
                                R=p["v"]["R"],
                                Rmax=p["v"]["Rmax"],
                                P=p["v"]["P"],
                                gain=p["v"]["gain"],
                                mean_service_ms=p["v"]["mean_service_ms"],
                                group=self.morph(p),
                                channel=p["channel"],
                                diversity_in_lineage=p["diversity_in_lineage"],
                            )
                            for p in pool
                        ],
                    )
                )
                if not pool:
                    break
            completed.extend(p for p in pool if p["coverage"] == self.all)
            assert len(completed) <= 256
            logs.append(
                dict(
                    order_index=oi,
                    model_order=[self.d.models[i] for i in order],
                    layers=layers,
                )
            )
        paths, selection = self.choose(completed, 64)
        assert len(paths) <= 64
        return paths, dict(
            seconds=time.perf_counter() - st,
            capacity_seconds=self.capacity_seconds - oldtime,
            capacity_calls=self.capacity_calls - oldcalls,
            state_extensions=total,
            orders=logs,
            final_structures=len(paths),
            risk=None if risk is None else np.asarray(risk).tolist(),
            max_live_beam_paths=max(
                (l["live_paths"] for o in logs for l in o["layers"]), default=0
            ),
            max_paths_per_dp_state=max(
                (l["max_per_state"] for o in logs for l in o["layers"]), default=0
            ),
            max_temporary_extensions=max_temp,
            max_layer_expansions=max(
                (l["counts"]["extensions"] for o in logs for l in o["layers"]),
                default=0,
            ),
            final_selection=selection,
            final_channels=[
                dict(
                    state=p["state"],
                    channel=p["channel"],
                    group=self.morph(p),
                    diversity_in_lineage=p["diversity_in_lineage"],
                )
                for p in paths
            ],
            grouping_seconds=self.group_time - oldgroup,
            grouping_calls=self.group_calls - oldgroupcalls,
            beam_selection_seconds=sum(
                l["selection"]["selection_seconds"] for o in logs for l in o["layers"]
            )
            + selection["selection_seconds"],
        )


def global_pool(d, p, constructor, H, rng, sampler, random=False):
    pool, meta = original_pool(d, p, constructor, H, rng, sampler, False)
    if constructor.diversity:
        channels = {tuple(v["state"]): v for v in meta["final_channels"]}
        for key, v in pool.items():
            v.update(
                {
                    k: channels[tuple(v["state"])][k]
                    for k in ["channel", "group", "diversity_in_lineage"]
                }
            )
        for v in meta["candidates"]:
            v.update(
                {
                    k: channels[tuple(v["state"])][k]
                    for k in ["channel", "group", "diversity_in_lineage"]
                }
            )
    return pool, meta
