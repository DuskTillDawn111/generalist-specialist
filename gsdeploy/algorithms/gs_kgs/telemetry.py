"""Transparent clocks/counters; all decisions remain in original functions."""

from contextlib import contextmanager
from unittest.mock import patch
from collections import defaultdict
import time


@contextmanager
def kgs_clocks():
    from .knapsack import Construct

    values = defaultdict(float)
    old = Construct.insert

    def insert(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return old(self, *args, **kwargs)
        finally:
            values["DP_Beam_maintenance_nested"] += time.perf_counter() - started
            values["DP_Beam_insert_calls"] += 1

    with patch.object(Construct, "insert", insert):
        yield values
