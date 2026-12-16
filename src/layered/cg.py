"""Zero-sum mixed strategies by column generation with certified bounds.

Master (restricted to columns Y'):  the attacker's side of the minimax LP,
    max nu  s.t.  nu <= sum_t mu_t a_t(y)  for y in Y',  sum_t mu_t = 1, mu >= 0,
whose optimal mu are the attacker's mixed strategy and whose value is the
restricted master value (an upper bound on v_mix).  Its row duals give the
defender's mixture over Y'.

Pricing at any attacker strategy mu in the simplex:
    v(mu) = min_{y in Y} sum_t mu_t a_t(y),
a multiple-choice knapsack problem under a single budget (one group per target
with mu_t > 0).  Every v(mu) is a lower bound on v_mix, and so is any dual
bound of the pricing MILP; the method stops when the best certified lower
bound is within ``tol`` (relative) of the master value.

Stabilization (Wentges smoothing): pricing is done at mu_s = s mu_center +
(1 - s) mu_master, where mu_center is the strategy with the best lower bound;
when the priced column does not improve the master (a mispricing), pricing is
repeated at mu_master.
"""
from __future__ import annotations

import time

import highspy
import numpy as np

from .instance import Instance, target_p, cost_of
from .menus import build_menus, frontier
from .milp import Model, INF
from .td import td_zero_sum


def _master(Acols, T):
    """Attacker-side master LP.  Acols: (|T|, K) attacker utilities."""
    h, K = Acols.shape
    mod = Model()
    mu = mod.var(h, 0.0, INF)
    nu = mod.var(1, -INF, INF, cost=-1.0)[0]
    r = np.repeat(np.arange(K), h + 1)
    j = np.tile(np.r_[mu, nu], K)
    v = np.column_stack([-Acols.T, np.ones(K)]).ravel()
    mod.rows(r, j, v, -INF, np.zeros(K))
    mod.row(mu, np.ones(h), 1.0, 1.0)
    res = mod.solve(1e6, relax=True)
    if res["status"] != "optimal":
        raise RuntimeError("master LP not solved: " + res["status"])
    x = res["x"]
    m = np.maximum(x[mu], 0.0)
    m = m / m.sum()
    xdual = np.abs(res["row_dual"][:K])
    return -res["obj"], m, xdual


class Pricer:
    """MCKP pricing over each target's configurations (single budget: frontier only)."""

    def __init__(self, inst: Instance, T):
        self.inst = inst
        self.M = build_menus(inst)
        self.T = np.asarray(T)
        if inst.single_budget():
            F = frontier(self.M, inst.n)
            self.cand = F.idx                    # attacker-utility frontier = p frontier
        else:
            self.cand = np.arange(self.M.K)
        M = self.M
        self.cmin = np.full(inst.n, np.iinfo(np.int64).max)
        np.minimum.at(self.cmin, M.tid, M.cost)
        self.kmin = np.empty(inst.n, np.int64)   # a cheapest configuration (prefer empty)
        for t in range(inst.n):
            blk = np.arange(M.start[t], M.start[t + 1])
            self.kmin[t] = blk[np.lexsort((M.mask[blk] != 0, M.cost[blk]))[0]]

    def price(self, mu_T, time_limit, rel_gap):
        inst, M = self.inst, self.M
        w = np.zeros(inst.n)
        w[self.T] = mu_T
        sup = w > 0
        ks = self.cand[sup[M.tid[self.cand]]]
        fixed = ~sup
        bud = inst.B - int(M.cost[self.kmin[fixed]].sum())
        const = float((w * 0.0).sum())
        mod = Model()
        x = mod.var(len(ks), 0, 1, cost=w[M.tid[ks]] * M.a[ks], integer=True)
        tk = M.tid[ks]
        groups, gpos = np.unique(tk, return_inverse=True)
        mod.rows(gpos, x, np.ones(len(ks)), 1.0, 1.0)
        mod.row(x, M.cost[ks].astype(float), -INF, float(bud))
        if inst.cap is not None:
            bits = (M.mask[ks][:, None] >> np.arange(inst.m)) & 1
            used = np.zeros(inst.m, np.int64)
            for k in self.kmin[fixed]:
                used += M.bits(k, inst.m)
            rr, cc = np.nonzero(bits.T)
            mod.rows(rr, x[cc], np.ones(len(rr)), -INF, (inst.cap - used).astype(float))
        res = mod.solve(time_limit, rel_gap=rel_gap)
        y = None
        if res["x"] is not None:
            y = np.zeros((inst.n, inst.m), np.int8)
            for t in np.flatnonzero(fixed):
                y[t] = M.bits(self.kmin[t], inst.m)
            for k in ks[res["x"] > 0.5]:
                y[M.tid[k]] = M.bits(k, inst.m)
        return dict(status=res["status"], y=y, inc=res["obj"] + const, lb=res["bound"] + const,
                    groups=int(len(groups)), ncols=int(len(ks)), time=res["solve_time"])


def solve_mixed_cg(inst: Instance, time_limit=120.0, max_iter=100000, tol=1e-6,
                   stabilize=0.5, pricing_gap=1e-4, init="td"):
    """Certified column generation for the zero-sum mixed-strategy game.

    The attacker's utilities a_t(y) are the payoffs of the game (kappa = 1 and
    the defender's loss equals the attacker's utility up to scaling)."""
    t0 = time.perf_counter()
    deadline = t0 + time_limit
    inst_T = inst
    # targets that can be a best response for some deployment (budget-aware)
    M0 = build_menus(inst)
    amin = np.full(inst.n, np.inf); np.minimum.at(amin, M0.tid, np.where(M0.cost <= inst.B, M0.a, np.inf))
    amax = np.full(inst.n, -np.inf); np.maximum.at(amax, M0.tid, M0.a)
    T = np.flatnonzero(amax >= amin.max())
    pr = Pricer(inst, T)
    cols, keys = [], set()

    def add(y):
        key = np.asarray(y, np.int8).tobytes()
        if key in keys:
            return False
        keys.add(key)
        cols.append(np.asarray(y, np.int8))
        return True

    pure = None
    if init == "td" and inst.single_budget():
        pz = td_zero_sum(inst, M0)
        pure = pz["value"]
        add(pz["y"])
    y0 = np.zeros((inst.n, inst.m), np.int8)
    if cost_of(inst, y0) <= inst.B:
        add(y0)
    # a column priced at the uniform attacker strategy over T
    p0 = pr.price(np.full(len(T), 1.0 / len(T)), max(0.1, deadline - time.perf_counter()), pricing_gap)
    if p0["y"] is not None:
        add(p0["y"])
    best_lb, mu_c = (p0["lb"] if np.isfinite(p0["lb"]) else -np.inf), np.full(len(T), 1.0 / len(T))
    hist = []
    t_rmp = t_price = 0.0
    status, it, flags = "iter_limit", 0, []
    gap_p = pricing_gap
    while it < max_iter:
        it += 1
        if time.perf_counter() >= deadline:
            status = "time_limit"
            break
        Acols = np.column_stack([inst.P[T] + inst.At[T] * target_p(inst, y)[T] for y in cols])
        ts = time.perf_counter()
        ub, mu, xd = _master(Acols, T)
        t_rmp += time.perf_counter() - ts
        if best_lb >= ub * (1 - tol):
            status = "optimal"
            break
        improved = False
        for s in ((stabilize, 0.0) if stabilize > 0 else (0.0,)):
            mu_s = s * mu_c + (1 - s) * mu
            rem = deadline - time.perf_counter()
            if rem <= 0:
                break
            ts = time.perf_counter()
            res = pr.price(mu_s, rem, gap_p)
            t_price += time.perf_counter() - ts
            if np.isfinite(res["lb"]) and res["lb"] > best_lb:
                best_lb, mu_c = res["lb"], mu_s
            if res["y"] is None:
                continue
            red = float(np.dot(mu, inst.P[T] + inst.At[T] * target_p(inst, res["y"])[T])) - ub
            if red < -tol * ub:
                if not add(res["y"]):
                    flags.append(f"duplicate column at iteration {it}")
                    status = "numerical"
                    break
                improved = True
                break
        hist.append(dict(it=it, ub=ub, lb=best_lb, ncols=len(cols), supp=int((mu > 1e-9).sum())))
        if status == "numerical":
            break
        if best_lb >= ub * (1 - tol):
            status = "optimal"
            break
        if not improved:
            # no improving column at the requested pricing gap: tighten it
            if gap_p <= 1e-9:
                flags.append("pricing gap exhausted")
                status = "numerical"
                break
            gap_p = max(1e-9, gap_p * 1e-2)
    el = time.perf_counter() - t0
    Acols = np.column_stack([inst.P[T] + inst.At[T] * target_p(inst, y)[T] for y in cols])
    ub, mu, xd = _master(Acols, T)
    out = dict(method="CG", status=status, ub=float(ub), lb=float(best_lb),
               gap=float(max(0.0, (ub - best_lb) / ub)), iters=it, ncols=len(cols),
               supp_att=int((mu > 1e-9).sum()), supp_def=int((xd > 1e-9).sum()), h=int(len(T)),
               time=el, time_master=t_rmp, time_pricing=t_price, flags=flags, hist=hist)
    if pure is not None:
        out["pure"] = float(pure)
        out["vor_lo"] = float(1 - ub / pure)          # guaranteed reduction
        out["vor_hi"] = float(1 - best_lb / pure)     # largest possible reduction
    return out


def mixed_lp_enumerate(inst: Instance):
    """Full minimax LP over all feasible deployments (validation only)."""
    from itertools import product
    pairs = list(zip(*np.nonzero(inst.app)))
    cols = []
    for bits in product((0, 1), repeat=len(pairs)):
        y = np.zeros((inst.n, inst.m), np.int8)
        for (t, l), b in zip(pairs, bits):
            y[t, l] = b
        if cost_of(inst, y) <= inst.B and (inst.cap is None or np.all(y.sum(0) <= inst.cap)):
            cols.append(y)
    T = np.arange(inst.n)
    Acols = np.column_stack([inst.P + inst.At * target_p(inst, y) for y in cols])
    ub, mu, xd = _master(Acols, T)
    return float(ub)
