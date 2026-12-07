"""Unique candidate: call the measured historical S implementation unchanged."""

from .search import optimize as historical_S


def optimize(config, scene, initial, factory, seed, **kwargs):
    # No public mechanism switches: S is the only selected candidate.
    return historical_S(
        config,
        scene,
        initial,
        factory,
        seed,
        "GS-KGS",
        structure_exploration=True,
        diversity=False,
        **kwargs,
    )
