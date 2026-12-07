"""PARC + PWAS Eq.(13), re-expressed for scipy/HiGHS.

Reference: mjzhu-p/PWAS commit 739ef7d, acquisition.py acq_explore_intEncoded.
Continuous max-box and categorical mean Hamming exploration are retained.
Changes: valid bound-derived M, min(20,N) history, feasible timeout incumbents,
explicit solver status, optional exact quality term, and a finite-grid audit.
"""

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


class LinearModel:
    def __init__(self):
        self.lb, self.ub, self.integrality, self.cost = [], [], [], []
        self.rows, self.lo, self.hi = [], [], []

    def variables(self, size, low=0.0, high=1.0, integer=0):
        ids = np.arange(len(self.lb), len(self.lb) + size)
        self.lb.extend(np.broadcast_to(low, (size,)).tolist())
        self.ub.extend(np.broadcast_to(high, (size,)).tolist())
        self.integrality.extend(np.broadcast_to(integer, (size,)).tolist())
        self.cost.extend([0.0] * size)
        return ids

    def constraint(self, row, lower=-np.inf, upper=np.inf):
        self.rows.append({int(k): float(v) for k, v in row.items() if v != 0})
        self.lo.append(lower)
        self.hi.append(upper)

    def solve(self, seconds):
        ii, jj, vv = [], [], []
        for i, row in enumerate(self.rows):
            for j, value in row.items():
                ii.append(i)
                jj.append(j)
                vv.append(value)
        A = coo_matrix((vv, (ii, jj)), shape=(len(self.rows), len(self.lb))).tocsc()
        started = time.perf_counter()
        r = milp(
            np.array(self.cost),
            integrality=np.array(self.integrality),
            bounds=Bounds(self.lb, self.ub),
            constraints=LinearConstraint(A, self.lo, self.hi),
            options={"time_limit": float(seconds), "mip_rel_gap": 1e-4},
        )
        feasible = r.x is not None and np.isfinite(r.x).all()
        if feasible:
            ax = A @ r.x
            feasible = bool(
                (r.x >= np.array(self.lb) - 1e-6).all()
                and (r.x <= np.array(self.ub) + 1e-6).all()
                and (ax >= np.array(self.lo) - 1e-6).all()
                and (ax <= np.array(self.hi) + 1e-6).all()
                and (abs((r.x - np.rint(r.x)) * self.integrality) <= 1e-6).all()
            )

        def finite(value):
            return float(value) if value is not None and np.isfinite(value) else None

        info = dict(
            status=int(r.status),
            message=r.message,
            feasible_incumbent=feasible,
            gap=finite(getattr(r, "mip_gap", None)),
            objective=finite(r.fun),
            seconds=time.perf_counter() - started,
            variables=len(self.lb),
            binary_or_integer=int(sum(self.integrality)),
            constraints=len(self.rows),
            binary=sum(
                int(i and l == 0 and u == 1)
                for i, l, u in zip(self.integrality, self.lb, self.ub)
            ),
            integer_nonbinary=sum(
                int(i and not (l == 0 and u == 1))
                for i, l, u in zip(self.integrality, self.lb, self.ub)
            ),
            continuous=len(self.lb) - int(sum(self.integrality)),
            nodes=finite(getattr(r, "mip_node_count", None)),
            best_bound=finite(getattr(r, "mip_dual_bound", None)),
            timeout=bool(r.status == 1),
            feasible_timeout=bool(r.status == 1 and feasible),
            solver="scipy.optimize.milp / HiGHS",
            time_limit=seconds,
            mip_rel_gap=1e-4,
        )
        return r.x if feasible else None, info
