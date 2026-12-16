"""Random instance families U and H (Section 7 and Section EC.4).

Every draw is made by one NumPy generator seeded with (family, n, m, seed), in
the order written below, so an instance does not depend on the budget share
phi or on side constraints, which are applied afterwards.  Costs are integer
numbers of cents (cost_unit = 0.01).
"""
from __future__ import annotations

import math

import numpy as np

from .instance import Instance

FAMILY_CODE = {"U": 1, "H": 2}


def base_instance(family: str, n: int, m: int, seed: int) -> Instance:
    rng = np.random.default_rng([FAMILY_CODE[family], n, m, seed])
    if family == "U":
        D = rng.uniform(0.5, 1.5, n)
        eps = rng.standard_normal(n)
        At = D ** 0.7 * np.exp(0.2 * eps)
        app = np.ones((n, m), bool)
    elif family == "H":
        D = rng.lognormal(0.0, 1.0, n)
        eps = rng.standard_normal(n)
        At = D ** 0.7 * np.exp(0.5 * eps)
        app = rng.uniform(size=(n, m)) < 0.8
        empty = np.flatnonzero(~app.any(axis=1))
        app[empty, rng.integers(0, m, len(empty))] = True     # repair: at least one layer
    else:
        raise ValueError(family)
    V = rng.uniform(0.3, 1.0, n)
    e = rng.uniform(0.2, 0.7, m)
    base = rng.integers(1, 11, m)
    d = np.minimum(0.9, e[None, :] * rng.uniform(0.8, 1.2, (n, m)))
    c = np.round(100 * base[None, :] * rng.uniform(0.8, 1.2, (n, m)))
    inst = Instance(V=V, A=At, D=D, d=d, c=c, app=app, B=0, cost_unit=0.01,
                    name=f"{family}-n{n}-m{m}-s{seed}",
                    meta=dict(family=family, n=n, m=m, seed=seed))
    return inst


def make(family: str, n: int, m: int, seed: int, phi: float, cap_share=None,
         zero_sum=False) -> Instance:
    """Instance with budget phi * (cost of deploying every applicable layer)
    and, optionally, a capacity of ceil(cap_share * n) units per technology.
    zero_sum=True sets D = A (kappa = 1)."""
    base = base_instance(family, n, m, seed)
    B = int(math.floor(phi * base.total_cost()))
    cap = None if cap_share is None else np.full(m, int(math.ceil(cap_share * n)), np.int64)
    inst = base.with_budget(B, cap=cap)
    if zero_sum:
        inst = type(base)(V=base.V, A=base.A, D=base.A, d=base.d, c=base.c, app=base.app, B=B,
                          cap=cap, cost_unit=base.cost_unit, name=base.name + "-zs", meta=dict(base.meta))
    inst.meta.update(phi=phi, cap_share=cap_share, zero_sum=zero_sum)
    return inst
