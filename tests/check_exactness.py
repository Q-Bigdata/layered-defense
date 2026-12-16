"""Validate the benchmark methods against complete enumeration (Section EC.4.2).

Factors are crossed: family {U, H} x dimensions {(3,3), (4,3), (2,5), (5,2)}
x budget share {0.1, 0.3, 0.6} x game {general-sum, zero-sum} x side
constraints {budget only, budget + capacities} x seeds {1, 2}.  Further blocks
use target-specific failure payoffs (TD, PROD, CONF) and correlated layers
(beta-factor menus; TD and CONF), and the mixed-strategy value of column
generation is compared with the full minimax LP over all deployments for both
families.  Usage: python tests/check_exactness.py [out.json]
"""
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import layered as L                                   # noqa: E402
from layered.instance import Instance                 # noqa: E402


def beta_factor_p(inst, beta):
    """Return the synthetic common-cause portfolio probability function."""
    def portfolio_probability(target, masks):
        masks = np.asarray(masks, np.int64)
        independent = np.ones(len(masks))
        for layer in range(inst.m):
            selected = ((masks >> layer) & 1).astype(bool)
            independent *= np.where(selected, inst.surv[target, layer], 1.0)
        return inst.V[target] * np.where(masks == 0, 1.0, beta + (1 - beta) * independent)

    return portfolio_probability


def enumerate_sse(inst, zero_sum=False):
    """min over feasible y of the favorable-tie SSE loss (or the attacker's
    best utility when zero_sum), by brute force, vectorized over y."""
    pairs = np.argwhere(inst.app)
    k = len(pairs)
    N = 2 ** k
    bits = ((np.arange(N)[:, None] >> np.arange(k)) & 1).astype(bool)
    Y = np.zeros((N, inst.n, inst.m), bool)
    Y[:, pairs[:, 0], pairs[:, 1]] = bits
    cost = (Y * inst.c[None]).sum(axis=(1, 2))
    ok = cost <= inst.B
    if inst.cap is not None:
        ok &= np.all(Y.sum(axis=1) <= inst.cap[None, :], axis=1)
    Y = Y[ok]
    if inst.custom_p is None:
        p = np.repeat(inst.V[None, :], len(Y), axis=0)
        for l in range(inst.m):
            on = Y[:, :, l] & inst.app[None, :, l]
            p = p * np.where(on, inst.surv[None, :, l], 1.0)
    else:
        masks = (Y.astype(np.int64) << np.arange(inst.m)).sum(axis=2)
        p = np.column_stack([inst.custom_p(t, masks[:, t]) for t in range(inst.n)])
    a = inst.P[None] + inst.At[None] * p
    b = inst.F[None] + inst.Dt[None] * p
    best = a.max(axis=1)
    if zero_sum:
        return float(best.min())
    loss = np.where(a == best[:, None], b, np.inf).min(axis=1)
    return float(loss.min())


def close(x, y, tol):
    return abs(x - y) <= tol * max(1.0, abs(y))


def main(out=None):
    t0 = time.time()
    rec = dict(comparisons=0, mismatches=[], counts={})

    def check(name, got, ref, tol=1e-6, info=""):
        rec["comparisons"] += 1
        rec["counts"][name] = rec["counts"].get(name, 0) + 1
        if got is None or not close(got, ref, tol):
            rec["mismatches"].append(dict(method=name, got=got, ref=ref, info=info))

    n_inst = 0
    for fam, (n, m), phi, zs, capf, seed in itertools.product(
            ["U", "H"], [(3, 3), (4, 3), (2, 5), (5, 2)], [0.1, 0.3, 0.6], [False, True],
            [False, True], [1, 2]):
        inst = L.make(fam, n, m, 1000 + seed, phi, cap_share=(0.5 if capf else None), zero_sum=zs)
        n_inst += 1
        info = f"{fam} n{n} m{m} phi{phi} zs{zs} cap{capf} s{seed}"
        ref = enumerate_sse(inst)
        for var in ("LL", "LL-D2"):
            r = L.solve_ll(inst, time_limit=30, variant=var)
            check(var, r.get("loss"), ref, info=info)
        r = L.solve_prod(inst, time_limit=30); check("PROD", r.get("loss"), ref, info=info)
        r = L.solve_conf(inst, time_limit=30); check("CONF", r.get("loss"), ref, info=info)
        if inst.single_budget():
            check("TD", L.td(inst)["loss"], ref, info=info)
        else:
            # LL+ with bounds from the single-budget relaxation
            rel = inst.with_budget(inst.B)
            Mr = L.build_menus(rel)
            zl = np.log(L.td_zero_sum(rel, Mr)["value"] - inst.P[0])
            wl = np.log(L.td(rel, Mr)["loss"] - inst.F[0])
            lam = L.min_feasible_lambda(rel, Mr)
            r = L.solve_ll(inst, time_limit=30, variant="LL+", z_lb=zl - 1e-9, obj_lb=wl - 1e-9, Lam=lam)
            check("LL+", r.get("loss"), ref, info=info)
        if zs:
            refz = enumerate_sse(inst, zero_sum=True)
            r = L.solve_ll_zs(inst, time_limit=30); check("LL-ZS", r.get("value"), refz, info=info)
            if inst.single_budget():
                check("TD-ZS", L.td_zero_sum(inst)["value"], refz, info=info)
                if seed == 1:
                    cg = L.solve_mixed_cg(inst, time_limit=60, tol=1e-7)
                    full = L.mixed_lp_enumerate(inst)
                    check("CG", cg["ub"] if cg["status"] == "optimal" else None, full, tol=1e-5, info=info)
    # target-specific failure payoffs: TD (raw scores), PROD, CONF
    rng = np.random.default_rng(7)
    for i in range(40):
        fam = "UH"[i % 2]
        n, m = [(3, 3), (4, 3), (2, 5), (5, 2)][i % 4]
        base = L.make(fam, n, m, 2000 + i, [0.1, 0.3, 0.6][i % 3])
        P = -rng.uniform(0, 1, n) * base.A
        F = rng.uniform(0, 0.3, n) * base.D
        inst = Instance(V=base.V, A=base.A, D=base.D, d=base.d, c=base.c, app=base.app, B=base.B,
                        P=P, F=F, cost_unit=base.cost_unit)
        n_inst += 1
        ref = enumerate_sse(inst)
        info = f"offsets {i}"
        check("TD[offsets]", L.td(inst)["loss"], ref, info=info)
        check("PROD[offsets]", L.solve_prod(inst, time_limit=30).get("loss"), ref, info=info)
        check("CONF[offsets]", L.solve_conf(inst, time_limit=30).get("loss"), ref, info=info)
    for i in range(30):
        fam = "UH"[i % 2]
        n, m = [(3, 3), (4, 3), (2, 5), (5, 2)][i % 4]
        base = L.make(fam, n, m, 3000 + i, [0.1, 0.3, 0.6][i % 3])
        inst = base.with_budget(base.B)
        inst.custom_p = beta_factor_p(base, [0.05, 0.2][i % 2])
        n_inst += 1
        ref = enumerate_sse(inst)
        info = f"ccf {i}"
        check("TD[ccf]", L.td(inst)["loss"], ref, info=info)
        check("CONF[ccf]", L.solve_conf(inst, time_limit=30).get("loss"), ref, info=info)
    rec["instances"] = n_inst
    rec["seconds"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in rec.items() if k != "mismatches"}, indent=1))
    print("mismatches:", len(rec["mismatches"]))
    for mm in rec["mismatches"][:20]:
        print(mm)
    if out:
        with open(out, "w") as f:
            json.dump(rec, f, indent=1)
    return rec


if __name__ == "__main__":
    result = main(sys.argv[1] if len(sys.argv) > 1 else None)
    raise SystemExit(bool(result["mismatches"]))
