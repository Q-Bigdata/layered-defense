"""Problem data for the layered deployment game.

Targets t = 0..n-1 and technologies (layers) l = 0..m-1.  Deploying layer l at
target t (y[t, l] = 1) costs c[t, l] (an integer number of cost units) and, in
the default independent-layer model, lets an attack on t pass the layer with
probability 1 - d[t, l].  The attack succeeds with probability

    p_t(y) = V_t * prod_l (1 - d[t, l]) ** y[t, l].

A successful attack gives the attacker A_t and costs the defender D_t; a failed
attack gives P_t and F_t.  The attacker's expected utility is
a_t = P_t + (A_t - P_t) p_t and the defender's expected loss is
b_t = F_t + (D_t - F_t) p_t.

Correlated layers (for example a beta-factor common-cause model) are supplied
as explicit local menus through ``custom_p``: a function that returns the
success probability of every configuration of a target.  The threshold
decomposition and the configuration MILP accept such menus; the log-linear
MILP does not, because it needs the independent-layer product.

All arrays derived from the data are computed once, in ``__post_init__``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class Instance:
    V: np.ndarray                      # (n,) baseline success probability in (0, 1]
    A: np.ndarray                      # (n,) attacker payoff on success
    D: np.ndarray                      # (n,) defender loss on success
    d: np.ndarray                      # (n, m) interdiction probability in [0, 1)
    c: np.ndarray                      # (n, m) integer costs (cost units)
    app: np.ndarray                    # (n, m) bool: layer applicable at target
    B: int                             # budget (cost units)
    P: Optional[np.ndarray] = None     # (n,) attacker payoff on failure (default 0)
    F: Optional[np.ndarray] = None     # (n,) defender loss on failure (default 0)
    cap: Optional[np.ndarray] = None   # (m,) unit capacity per technology
    extra_rows: Optional[list] = None  # [(t_idx, l_idx, coef, lo, hi), ...] on y
    custom_p: Optional[Callable] = None  # (t, masks:int array) -> p array
    cost_unit: float = 1.0             # monetary value of one cost unit
    name: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.V = np.asarray(self.V, dtype=float)
        self.A = np.asarray(self.A, dtype=float)
        self.D = np.asarray(self.D, dtype=float)
        self.d = np.asarray(self.d, dtype=float)
        self.app = np.asarray(self.app, dtype=bool)
        c = np.asarray(self.c)
        if not np.all(np.equal(np.round(c), c)):
            raise ValueError("costs must be integers (scale them by cost_unit)")
        self.c = np.where(self.app, np.round(c), 0).astype(np.int64)
        if np.any(self.c < 0):
            raise ValueError("costs must be nonnegative")
        self.B = int(self.B)
        n, m = self.d.shape
        self.n, self.m = n, m
        self.P = np.zeros(n) if self.P is None else np.asarray(self.P, dtype=float)
        self.F = np.zeros(n) if self.F is None else np.asarray(self.F, dtype=float)
        if self.cap is not None:
            self.cap = np.asarray(self.cap, dtype=np.int64)
        self.At = self.A - self.P           # attacker stake, > 0
        self.Dt = self.D - self.F           # defender stake, > 0
        if np.any(self.At <= 0) or np.any(self.Dt <= 0):
            raise ValueError("need A > P and D > F at every target")
        if np.any(self.V <= 0) or np.any(self.V > 1):
            raise ValueError("need 0 < V <= 1")
        dd = np.where(self.app, self.d, 0.0)
        if np.any(dd < 0) or np.any(dd >= 1):
            raise ValueError("need 0 <= d < 1 on applicable pairs")
        self.d = dd
        self.surv = 1.0 - self.d            # per-layer pass probability (exact op reused)
        self.ell = np.where(self.app, np.log1p(-self.d), 0.0)
        self.alpha = np.log(self.At * self.V)
        self.beta = np.log(self.Dt * self.V)
        self.rho = self.beta - self.alpha
        self.Lam = self.ell.sum(axis=1)     # most negative log-protection, all layers
        self.app_mask = (self.app.astype(np.int64) << np.arange(m, dtype=np.int64)).sum(axis=1)

    # ------------------------------------------------------------------
    def uniform_offsets(self, rtol=1e-12):
        """Assumption 1: target-independent failure payoffs."""
        okP = np.allclose(self.P, self.P[0], rtol=rtol, atol=rtol)
        okF = np.allclose(self.F, self.F[0], rtol=rtol, atol=rtol)
        return okP and okF

    def single_budget(self):
        return self.cap is None and not self.extra_rows

    def with_budget(self, B, cap=None, extra_rows=None):
        """Copy sharing the data with a different budget and side constraints."""
        return Instance(V=self.V, A=self.A, D=self.D, d=self.d, c=self.c, app=self.app,
                        B=int(B), P=self.P, F=self.F, cap=cap, extra_rows=extra_rows,
                        custom_p=self.custom_p, cost_unit=self.cost_unit,
                        name=self.name, meta=dict(self.meta))

    def total_cost(self):
        return int(self.c[self.app].sum())


# ----------------------------------------------------------------------
# Success probability of a deployment, computed exactly as in the menus
# ----------------------------------------------------------------------
def target_p(inst: Instance, y: np.ndarray) -> np.ndarray:
    """Success probability of every target under deployment y.

    The floating-point operations are those of ``menus.build_menus`` (one
    multiplication per applicable layer, in increasing layer order), so the
    scores of a deployment and of its configurations agree bit for bit."""
    y = np.asarray(y) > 0.5
    if inst.custom_p is not None:
        masks = ((y & inst.app).astype(np.int64) << np.arange(inst.m, dtype=np.int64)).sum(axis=1)
        return np.array([inst.custom_p(t, np.array([masks[t]]))[0] for t in range(inst.n)])
    p = inst.V.copy()
    for l in range(inst.m):
        on = y[:, l] & inst.app[:, l]
        p = p * np.where(on, inst.surv[:, l], 1.0)
    return p


def scores(inst: Instance, p: np.ndarray, t=None):
    """Attacker utility a and defender loss b for success probabilities p."""
    if t is None:
        return inst.P + inst.At * p, inst.F + inst.Dt * p
    return inst.P[t] + inst.At[t] * p, inst.F[t] + inst.Dt[t] * p


def evaluate(inst: Instance, y: np.ndarray) -> dict:
    """Strong Stackelberg outcome of the pure commitment y.

    Ties in the attacker's utility are exact (no tolerance) and are broken in
    the defender's favor.  ``margin`` is the attacker's utility gap between the
    attacked target and the best target outside the best-response set
    (+inf if every target is a best response)."""
    p = target_p(inst, y)
    a, b = scores(inst, p)
    best = a.max()
    br = np.flatnonzero(a == best)
    tau = int(br[np.argmin(b[br])])
    rest = np.ones(inst.n, bool)
    rest[br] = False
    margin = float(best - a[rest].max()) if rest.any() else np.inf
    return dict(loss=float(b[tau]), target=tau, ua=float(best), n_br=int(len(br)),
                margin=margin, rel_margin=margin / max(abs(best), 1e-300))


def cost_of(inst: Instance, y: np.ndarray) -> int:
    y = np.asarray(y) > 0.5
    return int((inst.c * (y & inst.app)).sum())


def feasible(inst: Instance, y: np.ndarray) -> bool:
    y = np.asarray(y) > 0.5
    if np.any(y & ~inst.app):
        return False
    if cost_of(inst, y) > inst.B:
        return False
    if inst.cap is not None and np.any(y.sum(axis=0) > inst.cap):
        return False
    if inst.extra_rows:
        for (ti, li, coef, lo, hi) in inst.extra_rows:
            v = float(np.dot(coef, y[ti, li]))
            if v < lo - 1e-9 or v > hi + 1e-9:
                return False
    return True
