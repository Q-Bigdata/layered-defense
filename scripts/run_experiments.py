"""Synthetic benchmarks in Section 7 (E1, E2, E3, E4 and E6).

Each job builds its instance from (family, n, m, seed, phi, ...) and runs one
method; one JSON line per job is appended to results/raw/<exp>.jsonl, so an
interrupted run resumes where it stopped.  The design is fixed in advance:
no size is skipped because a smaller one failed.

    python scripts/run_experiments.py E1M --workers 2

HiGHS runs single-threaded (threads = 1) and BLAS/OpenMP are pinned to one
thread, so ``--workers`` processes never oversubscribe the cores.  Timing
experiments of the decomposition (E1T, E3T, E6) are run with --workers 1.
"""
import argparse
import itertools
import json
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

PHI = {"U": (0.05, 0.15), "H": (0.10, 0.25)}
TL = 60.0          # MILP time limit (s)
TL_CG = 120.0      # column-generation time limit (s)


def jobs(exp):
    """Fixed experimental design.  Suffix T: timing runs of the decomposition
    (run alone, one worker); suffix M: MILP runs (two single-thread workers)."""
    J = []
    seeds = range(1, 6)
    if exp == "E1T":          # TD, all sizes
        for fam, m, n, s in itertools.product("UH", (4, 6, 8), (100, 200, 400, 800, 1600, 3200), seeds):
            for phi in PHI[fam]:
                J.append(dict(exp=exp, family=fam, n=n, m=m, seed=s, phi=phi, method="TD"))
    elif exp == "E1M":        # matched block: every formulation on every instance
        for fam, m, n, s in itertools.product("UH", (4, 8), (25, 50, 100), seeds):
            for phi in PHI[fam]:
                meths = ("LL", "LL-D2", "PROD", "CONF") if n <= 50 else ("LL",)
                for meth in meths:
                    J.append(dict(exp=exp, family=fam, n=n, m=m, seed=s, phi=phi, method=meth))
    elif exp == "E1L":        # LL on larger sizes (fixed design)
        for fam, m, n, s in itertools.product("UH", (4, 6, 8), (200,), seeds):
            for phi in PHI[fam]:
                J.append(dict(exp=exp, family=fam, n=n, m=m, seed=s, phi=phi, method="LL"))
    elif exp == "E2":         # budget + technology capacities
        for fam, n, s, cs in itertools.product("UH", (50, 100, 200), seeds, (0.2, 0.4)):
            phi = {"U": 0.15, "H": 0.25}[fam]
            meths = ("LL", "LL+", "PROD", "CONF") if n <= 50 else ("LL", "LL+")
            for meth in meths:
                J.append(dict(exp=exp, family=fam, n=n, m=6, seed=s, phi=phi, cap_share=cs, method=meth))
    elif exp in ("E3T", "E3M"):   # zero-sum (LL-ZS up to 1,600 targets)
        for m, n, s in itertools.product((6, 8, 10), (400, 1600, 6400), seeds):
            if exp == "E3M" and n > 1600:
                continue
            J.append(dict(exp=exp, family="U", n=n, m=m, seed=s, phi=0.15, zero_sum=True,
                          method="TD-ZS" if exp == "E3T" else "LL-ZS"))
    elif exp == "E4":         # mixed strategies by column generation
        for fam, m, n, s in itertools.product("UH", (4, 6), (25, 50, 100), seeds):
            phi = {"U": 0.15, "H": 0.25}[fam]
            J.append(dict(exp=exp, family=fam, n=n, m=m, seed=s, phi=phi, zero_sum=True, method="CG"))
            if n == 50:
                J.append(dict(exp=exp, family=fam, n=n, m=m, seed=s, phi=phi, zero_sum=True, method="CG-nostab"))
    elif exp in ("E6T", "E6M"):   # number of technologies: TD vs LL
        for m, n, s in itertools.product((8, 10, 12, 14), (50, 100), range(1, 4)):
            J.append(dict(exp=exp, family="U", n=n, m=m, seed=s, phi=0.15,
                          method="TD" if exp == "E6T" else "LL"))
    else:
        raise ValueError(exp)
    return J


def key(j):
    return json.dumps({k: j[k] for k in sorted(j)}, sort_keys=True)


def _clean(r):
    out = {}
    for k, v in r.items():
        if k in ("y", "x", "hist"):
            continue
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, float) and v != v:
            v = None
        out[k] = v
    return out


def run_job(j):
    import numpy as np
    import layered as L
    t0 = time.perf_counter()
    inst = L.make(j["family"], j["n"], j["m"], j["seed"], j["phi"], cap_share=j.get("cap_share"),
                  zero_sum=j.get("zero_sum", False))
    t_inst = time.perf_counter() - t0
    meth = j["method"]
    rec = dict(j)
    rec.update(n=inst.n, m=inst.m, B=inst.B, inst_time=t_inst)
    # attackable targets (Theorem 1 screening; candidate set, not attainable set)
    rec["h_screen"] = int((inst.alpha >= np.max(inst.alpha + inst.Lam)).sum())
    if meth in ("TD", "TD-ZS"):
        # three repetitions; the reported time is their median (timing runs are short)
        f = L.td if meth == "TD" else L.td_zero_sum
        reps = [f(inst) for _ in range(3)]
        r = reps[0]
        ts = sorted(x["time"] for x in reps)
        r["time_all"] = [x["time"] for x in reps]
        r["time"] = ts[1]
        r["time_menu"] = sorted(x["time_menu"] for x in reps)[1]
    elif meth in ("LL", "LL-D2"):
        r = L.solve_ll(inst, time_limit=TL, variant=meth, root=True)
    elif meth == "LL+":
        tp = time.perf_counter()
        rel = inst.with_budget(inst.B)          # drop capacities: single-budget relaxation
        Mr = L.build_menus(rel)
        zl = float(np.log(L.td_zero_sum(rel, Mr)["value"] - inst.P[0]))
        wl = float(np.log(L.td(rel, Mr)["loss"] - inst.F[0]))
        lam = L.min_feasible_lambda(rel, Mr)
        pre = time.perf_counter() - tp
        r = L.solve_ll(inst, time_limit=TL - pre, variant="LL+", root=True,
                       z_lb=zl - 1e-9, obj_lb=wl - 1e-9, Lam=lam)
        r["pre_time"] = pre
        r["time"] += pre
        r["relax_loss"] = float(inst.F[0] + np.exp(wl))
    elif meth == "LL-ZS":
        r = L.solve_ll_zs(inst, time_limit=TL, root=True)
    elif meth == "PROD":
        r = L.solve_prod(inst, time_limit=TL, root=True)
    elif meth == "CONF":
        r = L.solve_conf(inst, time_limit=TL, root=True)
    elif meth == "CG":
        r = L.solve_mixed_cg(inst, time_limit=TL_CG)
    elif meth == "CG-nostab":
        r = L.solve_mixed_cg(inst, time_limit=TL_CG, stabilize=0.0)
    else:
        raise ValueError(meth)
    if "y" in r and r.get("y") is not None and inst.cap is not None:
        use = np.asarray(r["y"]).sum(axis=0)
        rec["cap_binding"] = int((use >= inst.cap).sum())
    if meth in ("CG", "CG-nostab") and r.get("hist"):
        rec["hist_ub"] = [h["ub"] for h in r["hist"][:: max(1, len(r["hist"]) // 50)]]
        rec["hist_lb"] = [h["lb"] for h in r["hist"][:: max(1, len(r["hist"]) // 50)]]
    rec.update(_clean(r))
    rec["method"] = meth                     # keep the job's label (e.g. CG-nostab)
    rec["wall"] = time.perf_counter() - t0
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=('E1T', 'E1M', 'E1L', 'E2', 'E3T', 'E3M', 'E4', 'E6T', 'E6M'))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--methods", default=None, help="comma-separated subset of methods to run")
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, "results", "raw", f"{a.exp}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            for line in f:
                r = json.loads(line)
                done.add(r["key"])
    todo = [j for j in jobs(a.exp) if key(j) not in done]
    if a.methods:
        keep = set(a.methods.split(","))
        todo = [j for j in todo if j["method"] in keep]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{a.exp}: {len(todo)} jobs to run ({len(done)} done)", flush=True)
    if a.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers, maxtasksperchild=20) as pool, open(out, "a") as f:
            for i, rec in enumerate(pool.imap_unordered(_run_keyed, todo)):
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(i, rec["method"], rec.get("status"), round(rec.get("wall", 0), 1), flush=True)
    else:
        with open(out, "a") as f:
            for i, j in enumerate(todo):
                rec = _run_keyed(j)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(i, rec["method"], rec.get("status"), round(rec.get("wall", 0), 1), flush=True)


def _run_keyed(j):
    try:
        rec = run_job(j)
    except Exception as e:                # record the failure, never hide it
        rec = dict(j, status="error", error=repr(e))
    rec["key"] = key(j)
    return rec


if __name__ == "__main__":
    main()
