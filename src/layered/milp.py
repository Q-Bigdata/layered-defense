"""Mixed-integer formulations, all solved with HiGHS (single thread).

LL       log-linear channeling formulation (Theorem 1)
LL+      LL strengthened by valid inequalities (Proposition 3)
LL-ZS    bottleneck formulation of the zero-sum case (Corollary 1)
LL-D2    LL with a defender-side big-M row per target (an ablation in the style
         of the D2 formulation of Casorran et al. 2019), with the tightest valid
         constant M^d_t = rho_t - min rho (Proposition 3(a))
PROD     product-space formulation: layer-by-layer McCormick linearization of
         the success probability, tightened with positive partial-product bounds
CONF     configuration formulation in the original payoff space: one binary
         variable per target and admissible configuration, exact products, and
         big-M rows on both sides; valid for arbitrary failure payoffs

Every result reports the solver status, the incumbent and dual bound mapped to
the defender's loss scale, the loss of the returned deployment under the exact
evaluator, the node count and the wall-clock times of model building and
solving.  Optionally the linear relaxation is solved first (root bound).
"""
from __future__ import annotations

import time

import highspy
import numpy as np
from scipy import sparse

from .instance import Instance, evaluate, cost_of, feasible
from .menus import build_menus

INF = highspy.kHighsInf
_STATUS = {
    highspy.HighsModelStatus.kOptimal: "optimal",
    highspy.HighsModelStatus.kTimeLimit: "time_limit",
    highspy.HighsModelStatus.kInfeasible: "infeasible",
    highspy.HighsModelStatus.kUnboundedOrInfeasible: "infeasible",
    highspy.HighsModelStatus.kInterrupt: "interrupted",
    highspy.HighsModelStatus.kMemoryLimit: "memory_limit",
}


class Model:
    """Minimal column/row builder."""

    def __init__(self):
        self.lb, self.ub, self.cost, self.integ = [], [], [], []
        self.ri, self.rj, self.rv, self.rlo, self.rhi = [], [], [], [], []
        self.nc = 0
        self.nr = 0

    def var(self, k, lb=0.0, ub=1.0, cost=0.0, integer=False):
        idx = np.arange(self.nc, self.nc + k)
        self.nc += k
        self.lb.append(np.broadcast_to(np.asarray(lb, float), (k,)).copy())
        self.ub.append(np.broadcast_to(np.asarray(ub, float), (k,)).copy())
        self.cost.append(np.broadcast_to(np.asarray(cost, float), (k,)).copy())
        self.integ.append(np.full(k, bool(integer)))
        return idx

    def rows(self, r, j, v, lo, hi):
        """Rows given as triples (local row index r, column j, value v)."""
        r = np.asarray(r, np.int64)
        lo = np.atleast_1d(np.asarray(lo, float))
        hi = np.atleast_1d(np.asarray(hi, float))
        k = max(len(lo), len(hi), int(r.max()) + 1 if len(r) else 0)
        for arr in (lo, hi):
            if len(arr) not in (1, k):
                raise ValueError("row bounds do not match the number of rows")
        lo = np.broadcast_to(lo, (k,))
        hi = np.broadcast_to(hi, (k,))
        self.ri.append(r + self.nr)
        self.rj.append(np.asarray(j, np.int64))
        self.rv.append(np.asarray(v, float))
        self.rlo.append(lo.copy())
        self.rhi.append(hi.copy())
        self.nr += k

    def row(self, j, v, lo, hi):
        j = np.asarray(j, np.int64)
        self.rows(np.zeros(len(j), np.int64), j, v, [lo], [hi])

    def build(self, relax=False):
        lp = highspy.HighsLp()
        lp.num_col_ = self.nc
        lp.num_row_ = self.nr
        lp.col_cost_ = np.concatenate(self.cost)
        lp.col_lower_ = np.concatenate(self.lb)
        lp.col_upper_ = np.concatenate(self.ub)
        lp.row_lower_ = np.concatenate(self.rlo) if self.nr else np.zeros(0)
        lp.row_upper_ = np.concatenate(self.rhi) if self.nr else np.zeros(0)
        if self.nr:
            A = sparse.coo_matrix((np.concatenate(self.rv), (np.concatenate(self.ri), np.concatenate(self.rj))),
                                  shape=(self.nr, self.nc)).tocsc()
            A.sum_duplicates()
            lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
            lp.a_matrix_.start_ = A.indptr
            lp.a_matrix_.index_ = A.indices
            lp.a_matrix_.value_ = A.data
            lp.a_matrix_.num_col_ = self.nc
            lp.a_matrix_.num_row_ = self.nr
        integ = np.concatenate(self.integ)
        if not relax:
            lp.integrality_ = [highspy.HighsVarType.kInteger if b else highspy.HighsVarType.kContinuous
                               for b in integ]
        return lp, integ

    def solve(self, time_limit=60.0, rel_gap=1e-6, abs_gap=0.0, relax=False, start=None):
        lp, integ = self.build(relax=relax)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("random_seed", 0)
        h.setOptionValue("time_limit", float(max(time_limit, 0.01)))
        h.setOptionValue("mip_rel_gap", float(rel_gap))
        h.setOptionValue("mip_abs_gap", float(abs_gap))
        h.passModel(lp)
        if start is not None:
            sol = highspy.HighsSolution()
            sol.col_value = list(start)
            sol.value_valid = True
            h.setSolution(sol)
        t0 = time.perf_counter()
        h.run()
        el = time.perf_counter() - t0
        st = h.getModelStatus()
        info = h.getInfo()
        out = dict(status=_STATUS.get(st, str(st)), solve_time=el, nvars=int(self.nc),
                   nrows=int(self.nr), nbin=int(integ.sum()))
        has = info.primal_solution_status == 2   # feasible point available
        out["x"] = np.array(h.getSolution().col_value) if has else None
        out["obj"] = float(info.objective_function_value) if has else np.nan
        if relax or not integ.any():
            out["bound"] = out["obj"] if out["status"] == "optimal" else np.nan
            out["nodes"] = 0
        else:
            db = info.mip_dual_bound
            out["bound"] = float(db) if np.isfinite(db) and abs(db) < 1e30 else np.nan
            out["nodes"] = int(info.mip_node_count)
        if relax:
            out["row_dual"] = np.array(h.getSolution().row_dual) if has else None
        return out


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _yvars(mod: Model, inst: Instance):
    ycol = -np.ones((inst.n, inst.m), np.int64)
    t, l = np.nonzero(inst.app)
    idx = mod.var(len(t), 0, 1, integer=True)
    ycol[t, l] = idx
    return ycol


def _resources(mod: Model, inst: Instance, ycol):
    t, l = np.nonzero(inst.app)
    mod.row(ycol[t, l], inst.c[t, l].astype(float), -INF, float(inst.B))
    if inst.cap is not None:
        mod.rows(l, ycol[t, l], np.ones(len(t)), -INF, inst.cap.astype(float))
    if inst.extra_rows:
        for (ti, li, coef, lo, hi) in inst.extra_rows:
            mod.row(ycol[ti, li], coef, lo, hi)


def _lam_rows(ycol, inst, T):
    """(row, col, val) triples of lambda_t(y) for t in T (one local row per t)."""
    r, j, v = [], [], []
    for k, t in enumerate(T):
        ls = np.flatnonzero(inst.app[t])
        r.append(np.full(len(ls), k))
        j.append(ycol[t, ls])
        v.append(inst.ell[t, ls])
    if not r:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    return np.concatenate(r), np.concatenate(j), np.concatenate(v)


def _extract_y(inst, ycol, x):
    y = np.zeros((inst.n, inst.m), np.int8)
    msk = ycol >= 0
    y[msk] = (x[ycol[msk]] > 0.5).astype(np.int8)
    return y


def _finish(inst, res, name, to_loss, y=None, t_build=0.0, lp=None, extra=None):
    out = dict(method=name, status=res["status"], solve_time=res["solve_time"], build_time=t_build,
               time=res["solve_time"] + t_build, nodes=res["nodes"], nvars=res["nvars"],
               nrows=res["nrows"], nbin=res["nbin"])
    out["obj_loss"] = to_loss(res["obj"]) if np.isfinite(res["obj"]) else np.nan
    out["bound_loss"] = to_loss(res["bound"]) if np.isfinite(res["bound"]) else np.nan
    if y is not None:
        ev = evaluate(inst, y)
        out.update(y=y, loss=ev["loss"], target=ev["target"], ua=ev["ua"], margin_att=ev["margin"],
                   feasible=feasible(inst, y), spend=cost_of(inst, y))
        ub = ev["loss"]
    else:
        ub = np.nan
    lb = out["bound_loss"]
    out["gap"] = float(max(0.0, (ub - lb) / ub)) if np.isfinite(ub) and np.isfinite(lb) and ub > 0 else np.nan
    if lp is not None:
        out["root_loss"] = to_loss(lp["obj"]) if lp["status"] == "optimal" else np.nan
        out["root_time"] = lp["solve_time"]
    if extra:
        out.update(extra)
    return out


def _check_ass1(inst):
    if not inst.uniform_offsets():
        raise ValueError("the log-linear formulations need target-independent failure payoffs")
    if inst.custom_p is not None:
        raise ValueError("the log-linear formulations need independent layers")


# ----------------------------------------------------------------------
# LL, LL+, LL-D2 and LL-ZS
# ----------------------------------------------------------------------
def solve_ll(inst: Instance, time_limit=60.0, variant="LL", root=False, abs_gap=1e-6,
             z_lb=None, Lam=None, obj_lb=None):
    """variant in {"LL", "LL+", "LL-D2"}.

    For "LL+": z_lb (log scale) and obj_lb (log-loss) are lower bounds from a
    relaxation (Proposition 3(b)); Lam is the budget-aware lower bound on the
    log-protection.  The log objective is solved to an absolute tolerance
    abs_gap, which bounds the relative error of the loss F + exp(.) by about
    abs_gap."""
    _check_ass1(inst)
    t0 = time.perf_counter()
    al, be, rho = inst.alpha, inst.beta, inst.rho
    Lam_t = inst.Lam if Lam is None else np.maximum(Lam, inst.Lam)
    zbar = float(al.max())
    zlo = float(np.max(al + Lam_t))
    if z_lb is not None:
        zlo = max(zlo, float(z_lb))
    T = np.flatnonzero(al >= zlo)
    if len(T) == 0:                     # numerical safety: keep the top target
        T = np.array([int(np.argmax(al))])
        zlo = float(al[T[0]] + Lam_t[T[0]])
    h = len(T)
    mod = Model()
    ycol = _yvars(mod, inst)
    q = mod.var(h, 0, 1, cost=rho[T] if variant != "LL-D2" else 0.0, integer=True)
    z = mod.var(1, zlo, zbar, cost=1.0 if variant != "LL-D2" else 0.0)[0]
    r, j, v = _lam_rows(ycol, inst, T)
    # (6)  z - lambda_t(y) >= alpha_t
    mod.rows(np.concatenate([r, np.arange(h)]), np.concatenate([j, np.full(h, z)]),
             np.concatenate([-v, np.ones(h)]), al[T], INF)
    if variant == "LL+":
        # zeta = sum_s alpha_s q_s ;  z <= zeta + lambda_t(y) - Lam_t (1 - q_t) ;  z <= zeta
        zeta = mod.var(1, float(al[T].min()), zbar)[0]
        mod.row(np.r_[zeta, q], np.r_[1.0, -al[T]], 0.0, 0.0)
        mod.rows(np.concatenate([r, np.arange(h), np.arange(h), np.arange(h)]),
                 np.concatenate([j, np.full(h, z), np.full(h, zeta), q]),
                 np.concatenate([-v, np.ones(h), -np.ones(h), -Lam_t[T]]), -INF, -Lam_t[T])
        mod.row([z, zeta], [1.0, -1.0], -INF, 0.0)
        if obj_lb is not None:
            mod.row(np.r_[z, q], np.r_[1.0, rho[T]], float(obj_lb), INF)
    else:
        # (7)  z - lambda_t(y) + M_t q_t <= alpha_t + M_t
        Mt = zbar - al[T] - Lam_t[T]
        mod.rows(np.concatenate([r, np.arange(h), np.arange(h)]),
                 np.concatenate([j, np.full(h, z), q]),
                 np.concatenate([-v, np.ones(h), Mt]), -INF, al[T] + Mt)
    if variant == "LL-D2":
        Md = rho[T] - rho[T].min()
        w = mod.var(1, float(np.min(be[T] + Lam_t[T])), float(be[T].max()), cost=1.0)[0]
        # w - lambda_t(y) - Md_t q_t >= beta_t - Md_t
        mod.rows(np.concatenate([r, np.arange(h), np.arange(h)]),
                 np.concatenate([j, np.full(h, w), q]),
                 np.concatenate([-v, np.ones(h), -Md]), be[T] - Md, INF)
    mod.row(q, np.ones(h), 1.0, 1.0)
    _resources(mod, inst, ycol)
    t_build = time.perf_counter() - t0
    Fc = float(inst.F[0])
    to_loss = lambda val: Fc + float(np.exp(val))
    lp = mod.solve(time_limit, relax=True) if root else None
    tl = time_limit - (lp["solve_time"] if lp else 0.0)
    res = mod.solve(tl, rel_gap=1e-12, abs_gap=abs_gap)
    y = _extract_y(inst, ycol, res["x"]) if res["x"] is not None else None
    return _finish(inst, res, variant, to_loss, y, t_build, lp, dict(h=int(h)))


def solve_ll_zs(inst: Instance, time_limit=60.0, root=False, abs_gap=1e-6):
    """Bottleneck formulation (Corollary 1); value on the attacker's scale."""
    _check_ass1(inst)
    t0 = time.perf_counter()
    al = inst.alpha
    zlo, zbar = float(np.max(al + inst.Lam)), float(al.max())
    T = np.flatnonzero(al >= zlo)
    mod = Model()
    ycol = _yvars(mod, inst)
    z = mod.var(1, zlo, zbar, cost=1.0)[0]
    r, j, v = _lam_rows(ycol, inst, T)
    h = len(T)
    mod.rows(np.concatenate([r, np.arange(h)]), np.concatenate([j, np.full(h, z)]),
             np.concatenate([-v, np.ones(h)]), al[T], INF)
    _resources(mod, inst, ycol)
    t_build = time.perf_counter() - t0
    Pc = float(inst.P[0])
    to_val = lambda val: Pc + float(np.exp(val))
    lp = mod.solve(time_limit, relax=True) if root else None
    res = mod.solve(time_limit - (lp["solve_time"] if lp else 0.0), rel_gap=1e-12, abs_gap=abs_gap)
    out = dict(method="LL-ZS", status=res["status"], time=res["solve_time"] + t_build,
               solve_time=res["solve_time"], build_time=t_build, nodes=res["nodes"], h=int(h))
    if res["x"] is not None:
        y = _extract_y(inst, ycol, res["x"])
        ev = evaluate(inst, y)
        out.update(y=y, value=ev["ua"], feasible=feasible(inst, y))
        lb = to_val(res["bound"]) if np.isfinite(res["bound"]) else np.nan
        out["bound_value"] = lb
        out["gap"] = float(max(0.0, (ev["ua"] - lb) / ev["ua"])) if np.isfinite(lb) else np.nan
    if lp is not None:
        out["root_value"] = to_val(lp["obj"]) if lp["status"] == "optimal" else np.nan
    return out


# ----------------------------------------------------------------------
# PROD: product-space McCormick formulation (tightened)
# ----------------------------------------------------------------------
def _screen_utility(inst):
    pmin = inst.V * np.exp(inst.Lam)          # full protection (independent layers)
    ua_min = inst.P + inst.At * pmin
    ua_max = inst.P + inst.At * inst.V
    zmin = float(ua_min.max())
    T = np.flatnonzero(ua_max >= zmin)
    return T, ua_min, ua_max, zmin


def solve_prod(inst: Instance, time_limit=60.0, root=False, rel_gap=1e-6):
    if inst.custom_p is not None:
        raise ValueError("PROD needs independent layers")
    t0 = time.perf_counter()
    T, ua_min, ua_max, zmin = _screen_utility(inst)
    zmax = float(ua_max[T].max())
    mod = Model()
    ycol = _yvars(mod, inst)
    pexpr = {}                              # t -> (col of p_t) or constant
    for t in T:
        ls = np.flatnonzero(inst.app[t])
        ls = ls[np.argsort(-inst.d[t, ls], kind="stable")]   # strongest layer first
        V = inst.V[t]
        if len(ls) == 0:
            pexpr[t] = ("const", V)
            continue
        L = V                               # lower bound of pi_{t, j-1}
        # j = 1: pi_1 = V - d V y
        pi = mod.var(1, V * inst.surv[t, ls[0]], V)[0]
        mod.row([pi, ycol[t, ls[0]]], [1.0, inst.d[t, ls[0]] * V], V, V)
        L = V * inst.surv[t, ls[0]]
        for l in ls[1:]:
            u = mod.var(1, 0.0, V)[0]
            pn = mod.var(1, L * inst.surv[t, l], V)[0]
            yl = ycol[t, l]
            mod.row([pn, pi, u], [1.0, -1.0, inst.d[t, l]], 0.0, 0.0)      # pi_j = pi_{j-1} - d u
            mod.row([u, yl], [1.0, -L], 0.0, INF)                            # u >= L y
            mod.row([u, pi, yl], [1.0, -1.0, -V], -V, INF)                   # u >= pi - V (1 - y)
            mod.row([u, yl], [1.0, -V], -INF, 0.0)                           # u <= V y
            mod.row([u, pi, yl], [1.0, -1.0, -L], -INF, -L)                  # u <= pi - L (1 - y)
            pi = pn
            L = L * inst.surv[t, l]
        pexpr[t] = ("var", pi)
    h = len(T)
    q = mod.var(h, 0, 1, integer=True)
    z = mod.var(1, zmin, zmax)[0]
    ud_min = inst.F + inst.Dt * inst.V * np.exp(inst.Lam)
    ud_max = inst.F + inst.Dt * inst.V
    wlb = float(ud_min[T].min())
    w = mod.var(1, wlb, float(ud_max[T].max()), cost=1.0)[0]
    for k, t in enumerate(T):
        Ma = zmax - ua_min[t]
        Md = ud_max[t] - wlb
        kind, val = pexpr[t]
        if kind == "const":
            ua, ud = inst.P[t] + inst.At[t] * val, inst.F[t] + inst.Dt[t] * val
            mod.row([z], [1.0], ua, INF)
            mod.row([z, q[k]], [1.0, Ma], -INF, ua + Ma)
            mod.row([w, q[k]], [1.0, -Md], ud - Md, INF)
        else:
            mod.row([z, val], [1.0, -inst.At[t]], inst.P[t], INF)
            mod.row([z, val, q[k]], [1.0, -inst.At[t], Ma], -INF, inst.P[t] + Ma)
            mod.row([w, val, q[k]], [1.0, -inst.Dt[t], -Md], inst.F[t] - Md, INF)
    mod.row(q, np.ones(h), 1.0, 1.0)
    _resources(mod, inst, ycol)
    t_build = time.perf_counter() - t0
    lp = mod.solve(time_limit, relax=True) if root else None
    res = mod.solve(time_limit - (lp["solve_time"] if lp else 0.0), rel_gap=rel_gap)
    y = _extract_y(inst, ycol, res["x"]) if res["x"] is not None else None
    return _finish(inst, res, "PROD", lambda v: float(v), y, t_build, lp, dict(h=int(h)))


# ----------------------------------------------------------------------
# CONF: configuration formulation in the original payoff space
# ----------------------------------------------------------------------
def solve_conf(inst: Instance, time_limit=60.0, root=False, rel_gap=1e-6, M=None):
    t0 = time.perf_counter()
    M = M if M is not None else build_menus(inst)
    n = inst.n
    amin = np.full(n, np.inf); np.minimum.at(amin, M.tid, M.a)
    amax = np.full(n, -np.inf); np.maximum.at(amax, M.tid, M.a)
    zmin = float(amin.max())
    T = np.flatnonzero(amax >= zmin)
    inT = np.zeros(n, bool); inT[T] = True
    keep_all = bool(inst.extra_rows)
    sel = inT[M.tid] | keep_all
    # targets outside T (and no extra rows) take a cheapest configuration
    fixed_cost = 0
    fixed_use = np.zeros(inst.m, np.int64)
    if not keep_all:
        for t in np.flatnonzero(~inT):
            blk = np.arange(M.start[t], M.start[t + 1])
            k = blk[np.lexsort((M.mask[blk] != 0, M.cost[blk]))[0]]
            fixed_cost += int(M.cost[k])
            fixed_use += M.bits(k, inst.m)
    ks = np.flatnonzero(sel)
    mod = Model()
    x = mod.var(len(ks), 0, 1, integer=True)
    tk = M.tid[ks]
    targets = np.unique(tk)
    tpos = np.searchsorted(targets, tk)
    mod.rows(tpos, x, np.ones(len(ks)), 1.0, 1.0)                  # one configuration per target
    h = len(T)
    q = mod.var(h, 0, 1, integer=True)
    zmax = float(amax[T].max())
    z = mod.var(1, zmin, zmax)[0]
    bmin = np.full(n, np.inf); np.minimum.at(bmin, M.tid, M.b)
    bmax = np.full(n, -np.inf); np.maximum.at(bmax, M.tid, M.b)
    wlb = float(bmin[T].min())
    w = mod.var(1, wlb, float(bmax[T].max()), cost=1.0)[0]
    pos_in_sel = {t: np.flatnonzero(tk == t) for t in T}
    for kq, t in enumerate(T):
        cols = x[pos_in_sel[t]]
        av = M.a[ks[pos_in_sel[t]]]
        bv = M.b[ks[pos_in_sel[t]]]
        Ma = zmax - amin[t]
        Md = bmax[t] - wlb
        mod.row(np.r_[z, cols], np.r_[1.0, -av], 0.0, INF)
        mod.row(np.r_[z, cols, q[kq]], np.r_[1.0, -av, Ma], -INF, Ma)
        mod.row(np.r_[w, cols, q[kq]], np.r_[1.0, -bv, -Md], -Md, INF)
    mod.row(q, np.ones(h), 1.0, 1.0)
    mod.row(x, M.cost[ks].astype(float), -INF, float(inst.B - fixed_cost))
    bits = ((M.mask[ks][:, None] >> np.arange(inst.m)) & 1)
    if inst.cap is not None:
        rr, cc = np.nonzero(bits.T)
        mod.rows(rr, x[cc], np.ones(len(rr)), -INF, (inst.cap - fixed_use).astype(float))
    if inst.extra_rows:
        for (ti, li, coef, lo, hi) in inst.extra_rows:
            jj, vv = [], []
            for t, l, cf in zip(ti, li, coef):
                kk = np.flatnonzero((tk == t) & (bits[:, l] == 1))
                jj.append(x[kk]); vv.append(np.full(len(kk), cf))
            mod.row(np.concatenate(jj), np.concatenate(vv), lo, hi)
    t_build = time.perf_counter() - t0
    lp = mod.solve(time_limit, relax=True) if root else None
    res = mod.solve(time_limit - (lp["solve_time"] if lp else 0.0), rel_gap=rel_gap)
    y = None
    if res["x"] is not None:
        y = np.zeros((n, inst.m), np.int8)
        if not keep_all:
            for t in np.flatnonzero(~inT):
                blk = np.arange(M.start[t], M.start[t + 1])
                k = blk[np.lexsort((M.mask[blk] != 0, M.cost[blk]))[0]]
                y[t] = M.bits(k, inst.m)
        on = ks[res["x"][x] > 0.5]
        for k in on:
            y[M.tid[k]] = M.bits(k, inst.m)
    return _finish(inst, res, "CONF", lambda v: float(v), y, t_build, lp,
                   dict(h=int(h), nconf=int(len(ks))))
