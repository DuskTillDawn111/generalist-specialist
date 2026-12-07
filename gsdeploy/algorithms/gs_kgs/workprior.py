"""Exact frozen prior algebra with two explicit physical-score ablations and clocks."""

import time
from types import MethodType
import numpy as np
from .workprior_quality import WorkPrior as FrozenPrior


def score(self, vectors, diagnostics=False):
    if not len(vectors):
        return np.empty(0)
    start = time.perf_counter()
    self.calls += len(vectors)
    w, n = self.arrays(vectors)
    dt = self.horizon / 60
    # Iterated average occupancy; shared-model categories compete for the
    # same replica capacity. No per-request routing/completion is computed.
    native = w * self.mean * self.count[self.ti] / self.horizon
    occ = native.copy()
    slow = np.ones_like(w)
    st = time.perf_counter()
    if self.ablation == "Abl-Interference":
        busy = native @ self.M
        occ = native / np.maximum(1, busy / n)[:, self.mi]
    for _ in range(0 if self.ablation == "Abl-Interference" else 4):
        peers = occ @ self.interaction.T
        peers -= occ * np.diag(self.interaction)[None, :] / n[:, self.mi]
        peers += (
            occ.sum(axis=1) >= self.model["high_overlap_correction"]["minimum_active"]
        )[:, None] * self.high
        slow = np.exp(-np.clip(peers, -2, 2))
        work = native * slow
        busy = work @ self.M
        occ = work / np.maximum(1, busy / n)[:, self.mi]
    self.meter.add("occupancy", time.perf_counter() - st)
    st = time.perf_counter()
    queued = np.zeros((len(w), len(self.domain.models)))
    if self.ablation == "Abl-Queue":
        tail = (w * (self.p95 * slow)) @ self.T
    else:
        delays = []
        for h in range(60):
            incoming = (w * self.work[h] * slow) @ self.M / n
            # FIFO fluid midpoint waiting approximation, plus input p95.
            wait = queued + np.maximum(0, incoming - dt) * 0.5
            task_delay = (w * (self.p95 * slow + wait[:, self.mi])) @ self.T
            delays.append(task_delay)
            queued = np.maximum(0, queued + incoming - dt)
        delays = np.stack(delays, axis=1)
        # Weighted mean and tail over nonempty bins capture burst concentration.
        tail = np.zeros((len(w), len(self.domain.tasks)))
        for t in range(len(self.domain.tasks)):
            valid = self.hist[:, t] > 0
            if not valid.any():
                continue
            order = np.argsort(delays[:, valid, t], axis=1)
            weights = np.broadcast_to(self.hist[valid, t], order.shape)
            cum = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
            idx = np.argmax(cum >= 0.95 * self.count[t], axis=1)
            tail[:, t] = np.take_along_axis(
                np.take_along_axis(delays[:, valid, t], order, axis=1),
                idx[:, None],
                axis=1,
            )[:, 0]
    D = (tail / self.latref * self.beta).sum(axis=1)
    self.meter.add("queue", time.perf_counter() - st)
    st = time.perf_counter()
    P = (w * self.quality * self.beta[self.ti]).sum(axis=1)
    if self.exact_quality:
        P = self.routed_quality(w)
    self.meter.add("quality", time.perf_counter() - st)
    power = self.model["power"]
    idle = power["idle_w"]
    cap = power["cap_w"]
    E = (idle + (cap - idle) * (-np.expm1(-(occ @ self.pcoef)))) / self.config[
        "reference_power_w"
    ]
    E *= 1 + queued.max(axis=1) / self.horizon
    weights = self.config["weights"]
    cost = (
        weights[1] * D
        + weights[2] * E
        - weights[0] * P
        + np.asarray(vectors) @ self.component_cost
    )
    self.meter.add("score_total", time.perf_counter() - start)
    if diagnostics:
        return dict(
            cost=cost,
            tail=tail,
            slow=slow,
            occ=occ,
            queued=queued,
            P=P,
            D=D,
            E=E,
            quality_cost=-weights[0] * P,
            latency_cost=weights[1] * D,
            energy_cost=weights[2] * E,
            memory_cost=np.asarray(vectors) @ self.component_cost,
        )
    return cost


def WorkPrior(domain, envelope, scene, quality, ablation, meter):
    p = FrozenPrior(domain, envelope, scene, quality)
    p.ablation = ablation
    p.meter = meter
    p.score = MethodType(score, p)
    return p
