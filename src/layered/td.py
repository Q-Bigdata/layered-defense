"""Threshold decomposition (Theorem 2) on raw menu scores.

The algorithms work directly with each configuration's attacker utility a,
defender loss b and integer cost.  They need neither logarithms, nor
independent layers, nor target-independent failure payoffs: only a single
budget linking the targets (Assumption 2).  Budget tests are exact integer
comparisons, and the attacker comparisons use the very floating-point scores
that ``instance.evaluate`` uses, so the returned deployment always attains the
reported value under the evaluator.
"""
from __future__ import annotations

import time

import numpy as np

from .instance import Instance, evaluate, cost_of
from .menus import Menus, build_menus, frontier, lookup_le


class StepFunction:
    """G(theta) = sum_t C_t(theta) and the extended per-target terms."""

    def __init__(self, inst: Instance, M: Menus):
        n = inst.n
        self.F = F = frontier(M, n)
        first = F.start[:-1]
        self.a1 = F.a[first]                     # smallest attainable utility per target
        self.c1 = F.cost[first]                  # its (largest frontier) cost
        last = F.start[1:] - 1
        self.cmin = F.cost[last]                 # cheapest configuration per target
        self.theta0 = float(self.a1.max())
        order = np.argsort(self.a1)
        self.top1_t = int(order[-1])
        self.top1 = float(self.a1[order[-1]])
        self.top2 = float(self.a1[order[-2]]) if n > 1 else -np.inf
        self.G0 = int(self.c1.sum())
        nonfirst = np.ones(len(F.idx), bool)
        nonfirst[first] = False
        ev = np.flatnonzero(nonfirst)
        dec = F.cost[ev - 1] - F.cost[ev]        # decrement when passing the breakpoint
        o = np.argsort(F.a[ev], kind="stable")
        self.ev_a = F.a[ev][o]
        self.cum = np.concatenate([[0], np.cumsum(dec[o])]).astype(np.int64)

    def G_ext(self, theta):
        """sum_t (c_t1 - decrements of t at breakpoints <= theta); equals G
        wherever every target can reach theta (theta >= theta0)."""
        j = np.searchsorted(self.ev_a, theta, side="right")
        return self.G0 - self.cum[j]

    def theta0_minus(self, t):
        """max over targets s != t of the smallest attainable utility."""
        t = np.asarray(t)
        return np.where(t == self.top1_t, self.top2, self.top1)


def _assemble(inst, M, S: StepFunction, tau, k_tau, theta):
    """Deployment: k_tau at tau, cheapest frontier point with a <= theta elsewhere."""
    y = np.zeros((inst.n, inst.m), dtype=np.int8)
    others = np.array([t for t in range(inst.n) if t != tau], dtype=np.int64)
    if len(others):
        pos = lookup_le(S.F, others, np.full(len(others), theta))
        if np.any(pos < 0):
            raise RuntimeError("assembly failed: a target cannot reach the threshold")
        for t, f in zip(others, S.F.idx[pos]):
            y[t] = M.bits(f, inst.m)
    y[tau] = M.bits(k_tau, inst.m)
    return y


def td(inst: Instance, M: Menus = None, pareto_only=False, margin=0.0, margin_mode="rel"):
    """Exact general-sum pure SSE under a single budget (Theorem 2(a)).

    pareto_only : restrict the attacked target to its Pareto-efficient
                  configurations (used to measure the value of strategic
                  under-protection).
    margin      : robustness margin.  The other targets must satisfy
                  a_t <= theta * exp(-margin) ("rel", for positive utilities)
                  or a_t <= theta - margin ("abs")."""
    if not inst.single_budget():
        raise ValueError("threshold decomposition needs a single budget (Assumption 2)")
    t0 = time.perf_counter()
    M = M if M is not None else build_menus(inst)
    t_menu = time.perf_counter() - t0
    S = StepFunction(inst, M)
    if int(S.cmin.sum()) > inst.B:
        return dict(method="TD", status="infeasible", time=time.perf_counter() - t0)
    cand = S.F.idx if pareto_only else np.arange(M.K)
    tau = M.tid[cand]
    theta = M.a[cand]
    if margin == 0.0:
        th_o = theta
    elif margin_mode == "rel":
        th_o = theta * np.exp(-margin)
    else:
        th_o = theta - margin
    ok = th_o >= S.theta0_minus(tau)
    # G_{-tau}(th_o) = G_ext(th_o) - C_tau^ext(th_o)
    pos = lookup_le(S.F, tau, th_o)
    c_tau_ext = np.where(pos >= 0, S.F.cost[np.maximum(pos, 0)], S.c1[tau])
    g_other = S.G_ext(th_o) - c_tau_ext
    ok &= (M.cost[cand] + g_other) <= inst.B
    if not ok.any():
        return dict(method="TD", status="infeasible", time=time.perf_counter() - t0)
    obj = np.where(ok, M.b[cand], np.inf)
    i = int(np.argmin(obj))
    k = int(cand[i])
    y = _assemble(inst, M, S, int(M.tid[k]), k, float(th_o[i]))
    el = time.perf_counter() - t0
    ev = evaluate(inst, y)
    assert cost_of(inst, y) <= inst.B
    assert ev["loss"] <= M.b[k], (ev, M.b[k])   # attained exactly under the evaluator
    return dict(method="TD", status="optimal", y=y, loss=float(ev["loss"]), obj=float(M.b[k]),
                target=ev["target"], ua=ev["ua"], margin_att=ev["margin"],
                attacked_cfg=int(M.mask[k]), attacked_cost=int(M.cost[k]),
                attacked_on_frontier=bool(np.isin(k, S.F.idx)),
                time=el, time_menu=t_menu, K=int(M.K), Kf=int(len(S.F.idx)))


def td_zero_sum(inst: Instance, M: Menus = None):
    """Smallest affordable cap on the attacker's utility (Theorem 2(b))."""
    if not inst.single_budget():
        raise ValueError("threshold decomposition needs a single budget (Assumption 2)")
    t0 = time.perf_counter()
    M = M if M is not None else build_menus(inst)
    t_menu = time.perf_counter() - t0
    S = StepFunction(inst, M)
    if int(S.cmin.sum()) > inst.B:
        return dict(method="TD-ZS", status="infeasible", time=time.perf_counter() - t0)
    cand = np.unique(np.concatenate([[S.theta0], S.F.a[S.F.a >= S.theta0]]))
    g = S.G_ext(cand)
    j = int(np.argmax(g <= inst.B))            # first affordable cap (cand sorted ascending)
    assert g[j] <= inst.B
    theta = float(cand[j])
    y = np.zeros((inst.n, inst.m), dtype=np.int8)
    pos = lookup_le(S.F, np.arange(inst.n), np.full(inst.n, theta))
    assert np.all(pos >= 0)
    for t, f in enumerate(S.F.idx[pos]):
        y[t] = M.bits(f, inst.m)
    el = time.perf_counter() - t0
    ev = evaluate(inst, y)
    assert cost_of(inst, y) <= inst.B and ev["ua"] == theta
    return dict(method="TD-ZS", status="optimal", y=y, theta=theta, value=theta,
                loss=float(ev["loss"]), time=el, time_menu=t_menu, K=int(M.K))


def min_feasible_lambda(inst: Instance, M: Menus):
    """Budget-aware most negative log-protection: min lambda_t(S) with c_t(S) <= B."""
    lam = np.log(M.p / inst.V[M.tid])
    lam = np.where(M.cost <= inst.B, lam, np.inf)
    out = np.full(inst.n, np.inf)
    np.minimum.at(out, M.tid, lam)
    return out
