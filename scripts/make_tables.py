"""Build synthetic benchmark tables and the performance profile from archived runs."""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW = os.path.join(ROOT, "results", "raw")
TAB = os.path.join(ROOT, "results", "tables")
TL = 60.0
NUM = {}


def load(exp):
    p = os.path.join(RAW, f"{exp}.jsonl")
    if not os.path.exists(p):
        return []
    out = []
    for l in open(p):
        r = json.loads(l)
        if "key" in r:                       # the job's method (e.g. CG-nostab) is authoritative
            r["method"] = json.loads(r["key"])["method"]
        out.append(add_root_gap(r) if exp in ("E1M", "E1L", "E2", "E6M") else r)
    return out


def sgm(times, shift=1.0):
    t = np.asarray(times, float)
    return float(np.exp(np.mean(np.log(t + shift))) - shift)


def solved(r):
    return r.get("status") == "optimal"


def ptime(r, limit=TL):
    """time if solved, else the limit (for shifted geometric means)."""
    return r["time"] if solved(r) else limit


def fmt_t(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if x < 0.01:
        return "$<$0.01"
    if x < 10:
        return f"{x:.2f}"
    if x < 100:
        return f"{x:.1f}"
    return f"{x:.0f}"


def fmt_p(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{100 * x:.1f}" if x < 0.9995 else "100"


def write(name, lines):
    with open(os.path.join(TAB, name), "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
def tab_td():
    R = [r for r in load("E1T") if r.get("status") == "optimal"]
    lines = []
    for n in (100, 200, 400, 800, 1600, 3200):
        cells = [f"{n:,}".replace(",", "{,}")]
        for fam in "UH":
            for m in (4, 6, 8):
                t = [r["time"] for r in R if r["family"] == fam and r["n"] == n and r["m"] == m]
                cells.append(f"{fmt_t(np.median(t))} ({fmt_t(max(t))})" if t else "--")
        lines.append(" & ".join(cells) + r" \\")
    write("tab_td.tex", lines)
    # scaling exponent: log time vs log K, per family and m, n >= 400
    exps = {}
    for fam in "UH":
        for m in (4, 6, 8):
            sel = [r for r in R if r["family"] == fam and r["m"] == m and r["n"] >= 400]
            if len(sel) > 3:
                b = np.polyfit(np.log([r["K"] for r in sel]), np.log([r["time"] for r in sel]), 1)[0]
                exps[f"{fam}{m}"] = round(float(b), 3)
    NUM["td_slope"] = exps
    NUM["td_max_time"] = max(r["time"] for r in R)
    NUM["td_count"] = len(R)
    NUM["td_attempted"] = len(load("E1T"))
    NUM["td_max_K"] = max(r["K"] for r in R)
    NUM["td_menu_share_median"] = float(np.median([r["time_menu"] / r["time"] for r in R]))
    big = [r for r in R if r["n"] == 3200]
    NUM["td_max_time_3200"] = max(r["time"] for r in big) if big else None
    NUM["td_dominated_attacked"] = int(sum(not r["attacked_on_frontier"] for r in R))
    NUM["td_med_U8_3200"] = float(np.median([r["time"] for r in R if r["family"] == "U" and r["m"] == 8 and r["n"] == 3200]))
    # TD against LL on every instance where both were run
    td = {(r["family"], r["n"], r["m"], r["seed"], r["phi"]): r["time"] for r in R}
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import layered as L
    pairs = []
    for exp in ("E1M", "E1L"):
        for x in load(exp):
            if x["method"] != "LL":
                continue
            k = (x["family"], x["n"], x["m"], x["seed"], x["phi"])
            if k not in td:
                inst = L.make(*k)
                td[k] = sorted(L.td(inst)["time"] for _ in range(3))[1]
            pairs.append((td[k], x["time"], k))
    NUM["td_vs_ll"] = [len(pairs), int(sum(a < b for a, b, _ in pairs))]
    NUM["td_vs_ll_exceptions"] = [[a, b, list(k)] for a, b, k in pairs if a >= b]
    NUM["h_screen_U_min_share"] = float(min(r["h_screen"] / r["n"] for r in R if r["family"] == "U"))
    NUM["h_screen_H_median_share"] = float(np.median([r["h_screen"] / r["n"] for r in R if r["family"] == "H"]))
    NUM["h_screen_H_range_share"] = [float(min(r["h_screen"] / r["n"] for r in R if r["family"] == "H")),
                                     float(max(r["h_screen"] / r["n"] for r in R if r["family"] == "H"))]


def td_opt():
    """TD optimum per instance key (family, n, m, seed, phi)."""
    out = {}
    for exp in ("E1T", "E1M", "E1L"):
        for r in load(exp):
            if r["method"] == "TD" and r.get("status") == "optimal":
                out[(r["family"], r["n"], r["m"], r["seed"], r["phi"])] = r["loss"]
    return out


def tab_matched():
    R = load("E1M")
    opt = td_opt()
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import layered as L
    for r in R:
        k = (r["family"], r["n"], r["m"], r["seed"], r["phi"])
        if k not in opt:
            opt[k] = L.td(L.make(*k))["loss"]
        r["opt"] = opt[k]
        r["root_gap_opt"] = (1 - r["root_loss"] / opt[k]) if r.get("root_loss") is not None else None
    meths = ("LL", "LL-D2", "PROD", "CONF")
    lines = []
    stats = {}
    for fam in "UH":
        for n in (25, 50):
            cells = [fam, str(n)]
            for meth in meths:
                sel = [r for r in R if r["family"] == fam and r["n"] == n and r["method"] == meth]
                if not sel:
                    cells += ["--"] * 3
                    continue
                ns = sum(solved(r) for r in sel)
                tt = sgm([ptime(r) for r in sel])
                g = [r["root_gap_opt"] for r in sel if r.get("root_gap_opt") is not None]
                rg = float(np.median(g)) if g else float("nan")
                cells += [f"{ns}/{len(sel)}", fmt_t(tt), fmt_p(max(rg, 0.0))]
            lines.append(" & ".join(cells) + r" \\")
    write("tab_matched.tex", lines)
    # paired statistics on the full matched block
    by = {}
    for r in R:
        k = (r["family"], r["n"], r["m"], r["seed"], r["phi"])
        by.setdefault(k, {})[r["method"]] = r
    full = {k: v for k, v in by.items() if all(m in v for m in meths)}
    NUM["matched_instances"] = len(full)
    for meth in meths:
        rs = [v[meth] for v in full.values()]
        NUM[f"matched_solved_{meth}"] = int(sum(solved(r) for r in rs))
        NUM[f"matched_sgm_{meth}"] = sgm([ptime(r) for r in rs])
        NUM[f"matched_rootgap_median_{meth}"] = float(np.median([r["root_gap_opt"] for r in rs if r.get("root_gap_opt") is not None]))
        ex = []
        for k, v in full.items():
            r = v[meth]
            if k not in opt:
                fam, n, m, s, phi = k
                opt[k] = L.td(L.make(fam, n, m, s, phi))["loss"]
            if not solved(r) and r.get("loss") is not None:
                ex.append(r["loss"] / opt[k] - 1)
        NUM[f"matched_unsolved_with_incumbent_{meth}"] = len(ex)
        NUM[f"matched_excess_median_{meth}"] = float(np.median(ex)) if ex else None
        NUM[f"matched_excess_max_{meth}"] = float(max(ex)) if ex else None
        # correctness: every solved run equals the TD optimum
        bad = [k for k, v in full.items() if solved(v[meth]) and abs(v[meth]["loss"] / opt[k] - 1) > 1e-5]
        NUM[f"matched_solved_mismatch_{meth}"] = len(bad)
    # LL and LL-D2 root bounds compared (Proposition 3(a))
    d = [v["LL"]["root_loss"] - v["LL-D2"]["root_loss"] for v in full.values()
         if v["LL"].get("root_loss") is not None and v["LL-D2"].get("root_loss") is not None]
    NUM["root_LL_minus_D2_min"] = float(min(d)) if d else None
    NUM["root_LL_gt_D2_count"] = int(sum(x > 1e-9 * 1 for x in d))
    NUM["root_pairs"] = len(d)
    # detailed supplement table by m and phi
    lines = []
    for fam in "UH":
        phis = sorted({r["phi"] for r in R if r["family"] == fam})
        for m in (4, 8):
            for phi in phis:
                cells = [fam, str(m), f"{phi:.2f}"]
                for n in (25, 50):
                    for meth in meths:
                        sel = [r for r in R if r["family"] == fam and r["n"] == n and r["m"] == m
                               and r["phi"] == phi and r["method"] == meth]
                        ns = sum(solved(r) for r in sel)
                        cells.append(f"{ns}" if sel else "--")
                lines.append(" & ".join(cells) + r" \\")
    write("tabS_matched_detail.tex", lines)
    # nodes and sizes
    NUM["matched_nodes_median"] = {m: float(np.median([v[m]["nodes"] for v in full.values() if solved(v[m])] or [np.nan]))
                                   for m in meths}


def add_root_gap(rec):
    if rec.get("root_loss") is not None and rec.get("loss") is not None and rec["loss"] > 0:
        rec["root_gap"] = max(0.0, (rec["loss"] - rec["root_loss"]) / rec["loss"])
    return rec


def profile_data():
    R = load("E1M")
    meths = ("LL", "LL-D2", "PROD", "CONF")
    by = {}
    for r in R:
        k = (r["family"], r["n"], r["m"], r["seed"], r["phi"])
        by.setdefault(k, {})[r["method"]] = r
    full = [v for v in by.values() if all(m in v for m in meths)]
    ratios = {m: [] for m in meths}
    for v in full:
        best = min(v[m]["time"] for m in meths if solved(v[m])) if any(solved(v[m]) for m in meths) else None
        for m in meths:
            ratios[m].append(v[m]["time"] / best if (best and solved(v[m])) else float("inf"))
    with open(os.path.join(TAB, "profile.json"), "w") as f:
        json.dump({m: [x if x != float("inf") else None for x in v] for m, v in ratios.items()}, f)


def tab_large_ll():
    R = [r for r in load("E1M") if r["n"] == 100 and r["method"] == "LL"] + load("E1L")
    lines = []
    for fam in "UH":
        for n in (100, 200):
            cells = [fam, str(n)]
            for m in (4, 6, 8):
                sel = [r for r in R if r["family"] == fam and r["m"] == m and r["n"] == n]
                ns = sum(solved(r) for r in sel)
                gaps = [r["gap"] for r in sel if not solved(r) and r.get("gap") is not None]
                cells += [f"{ns}/{len(sel)}" if sel else "--", fmt_t(sgm([ptime(r) for r in sel])) if sel else "--",
                          fmt_p(max(gaps)) if gaps else "--"]
            lines.append(" & ".join(cells) + r" \\")
    write("tabS_large_ll.tex", lines)
    opt = td_opt()
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import layered as L
    ex = []
    for r in R:
        if not solved(r) and r.get("loss") is not None:
            k = (r["family"], r["n"], r["m"], r["seed"], r["phi"])
            if k not in opt:
                opt[k] = L.td(L.make(*k))["loss"]
            ex.append(r["loss"] / opt[k] - 1)
    NUM["LLlarge_solved"] = int(sum(solved(r) for r in R))
    NUM["LLlarge_attempted"] = len(R)
    NUM["LLlarge_U_solved"] = [int(sum(solved(r) for r in R if r["family"] == "U")), sum(r["family"] == "U" for r in R)]
    NUM["LLlarge_H_solved"] = [int(sum(solved(r) for r in R if r["family"] == "H")), sum(r["family"] == "H" for r in R)]
    NUM["LLlarge_excess_median"] = float(np.median(ex)) if ex else None
    NUM["LLlarge_excess_max"] = float(max(ex)) if ex else None
    NUM["LLlarge_unsolved_with_inc"] = len(ex)
    gaps = [r["gap"] for r in R if not solved(r) and r.get("gap") is not None]
    NUM["LLlarge_gap_median"] = float(np.median(gaps)) if gaps else None
    NUM["LLlarge_gap_max"] = float(max(gaps)) if gaps else None


def tab_side():
    R = load("E2")
    meths = ("LL", "LL+", "PROD", "CONF")
    lines = []
    for fam in "UH":
        for n in (50, 100, 200):
            cells = [fam, str(n)]
            for meth in meths:
                sel = [r for r in R if r["family"] == fam and r["n"] == n and r["method"] == meth]
                if not sel:
                    cells += ["--", "--", "--"]
                    continue
                ns = sum(solved(r) for r in sel)
                gaps = [r["gap"] for r in sel if not solved(r) and r.get("gap") is not None]
                cells += [f"{ns}/{len(sel)}", fmt_t(sgm([ptime(r) for r in sel])),
                          fmt_p(max(gaps)) if gaps else "--"]
            lines.append(" & ".join(cells) + r" \\")
    write("tab_side.tex", lines)
    for meth in meths:
        sel = [r for r in R if r["method"] == meth]
        NUM[f"E2_solved_{meth}"] = int(sum(solved(r) for r in sel))
        NUM[f"E2_attempted_{meth}"] = len(sel)
        NUM[f"E2_sgm_{meth}"] = sgm([ptime(r) for r in sel]) if sel else None
        for n in (50, 100, 200):
            ss = [r for r in sel if r["n"] == n]
            NUM[f"E2_solved_{meth}_{n}"] = [int(sum(solved(r) for r in ss)), len(ss)]
    # paired LL vs LL+
    by = {}
    for r in R:
        by.setdefault((r["family"], r["n"], r["seed"], r["cap_share"]), {})[r["method"]] = r
    pr = [(v["LL"], v["LL+"]) for v in by.values() if "LL" in v and "LL+" in v]
    NUM["E2_pairs"] = len(pr)
    NUM["E2_LLplus_faster"] = int(sum(ptime(b) < ptime(a) for a, b in pr))
    NUM["E2_LL_only"] = int(sum(solved(a) and not solved(b) for a, b in pr))
    NUM["E2_LLplus_only"] = int(sum(solved(b) and not solved(a) for a, b in pr))
    rr = [b["root_loss"] / a["root_loss"] for a, b in pr if a.get("root_loss") and b.get("root_loss")]
    NUM["E2_root_ratio_LLplus_over_LL"] = [float(min(rr)), float(np.median(rr)), float(max(rr))] if rr else None
    # root gaps relative to the best known loss of each instance
    rg = []
    for v in by.values():
        best = min((r["loss"] for r in v.values() if r.get("loss") is not None), default=None)
        if best and "LL" in v and "LL+" in v and v["LL"].get("root_loss") and v["LL+"].get("root_loss"):
            rg.append((1 - v["LL"]["root_loss"] / best, 1 - v["LL+"]["root_loss"] / best))
    NUM["E2_rootgap_best_median"] = [float(np.median([x for x, _ in rg])), float(np.median([y for _, y in rg]))] if rg else None
    # binding capacities in the best known solution of each instance
    nb = tot = 0
    rel = []
    for k, rs in by.items():
        rs = list(rs.values())
        best = min((r for r in rs if r.get("loss") is not None), key=lambda r: r["loss"], default=None)
        if best is not None and best.get("cap_binding") is not None:
            tot += 1
            nb += best["cap_binding"] > 0
        lp = [r for r in rs if r["method"] == "LL+" and r.get("relax_loss")]
        opt = [r for r in rs if solved(r)]
        if lp and opt:
            rel.append(opt[0]["loss"] / lp[0]["relax_loss"] - 1)
    NUM["E2_binding"] = [int(nb), int(tot)]
    NUM["E2_capacity_effect"] = [float(min(rel)), float(np.median(rel)), float(max(rel))] if rel else None


def tab_zero_sum():
    T = load("E3T")
    M = load("E3M")
    lines = []
    for m in (6, 8, 10):
        for n in (400, 1600, 6400):
            a = [r for r in T if r["m"] == m and r["n"] == n]
            b = [r for r in M if r["m"] == m and r["n"] == n]
            gaps = [r["gap"] for r in b if not solved(r) and r.get("gap") is not None]
            cells = [str(m), f"{n:,}".replace(",", "{,}"),
                     f"{sum(solved(r) for r in a)}/{len(a)}", fmt_t(np.median([r['time'] for r in a])) if a else "--",
                     f"{sum(solved(r) for r in b)}/{len(b)}" if b else "--",
                     fmt_t(sgm([ptime(r) for r in b])) if b else "--",
                     fmt_p(max(gaps)) if gaps else "--"]
            lines.append(" & ".join(cells) + r" \\")
    write("tabS_zero_sum.tex", lines)
    NUM["E3_tdzs_max"] = max(r["time"] for r in T) if T else None
    NUM["E3_llzs_solved"] = [int(sum(solved(r) for r in M)), len(M)]


def tab_cg():
    R = load("E4")
    lines = []
    for fam in "UH":
        for m in (4, 6):
            for n in (25, 50, 100):
                sel = [r for r in R if r["family"] == fam and r["m"] == m and r["n"] == n and r["method"] == "CG"]
                if not sel:
                    continue
                ok = [r for r in sel if solved(r)]
                st = [r for r in sel if not solved(r)]
                share_p = np.median([r["time_pricing"] / max(r["time"], 1e-9) for r in sel])
                cells = [fam, str(m), str(n), f"{len(ok)}/{len(sel)}",
                         f"{np.mean([r['iters'] for r in sel]):.0f}",
                         fmt_t(np.median([r["time"] for r in sel])),
                         f"{100 * share_p:.0f}",
                         f"{np.mean([r['supp_att'] / r['n'] for r in sel]) * 100:.0f}",
                         fmt_p(max(r["gap"] for r in st)) if st else "--",
                         f"{100 * max(0.0, np.mean([r['vor_lo'] for r in ok])):.1f}" if ok else "--",
                         f"{100 * max(0.0, min(r['vor_lo'] for r in sel)):.1f}"]
                lines.append(" & ".join(cells) + r" \\")
    write("tab_cg.tex", lines)
    cg = [r for r in R if r["method"] == "CG"]
    ns = [r for r in R if r["method"] == "CG-nostab"]
    NUM["E4_solved"] = [int(sum(solved(r) for r in cg)), len(cg)]
    NUM["E4_status"] = {s: sum(r.get("status") == s for r in cg) for s in {r.get("status") for r in cg}}
    NUM["E4_vor_solved_range"] = [float(min(r["vor_lo"] for r in cg if solved(r))),
                                  float(max(r["vor_lo"] for r in cg if solved(r)))] if any(solved(r) for r in cg) else None
    NUM["E4_vor_lo_min_all"] = float(min(r["vor_lo"] for r in cg)) if cg else None
    NUM["E4_gap_max_stopped"] = float(max([r["gap"] for r in cg if not solved(r)] or [0]))
    NUM["E4_support_share_range"] = [float(min(r["supp_att"] / r["n"] for r in cg)), float(max(r["supp_att"] / r["n"] for r in cg))] if cg else None
    NUM["E4_supdef_eq_supatt"] = int(sum(r["supp_def"] == r["supp_att"] for r in cg))
    # stabilization ablation, paired on n = 50
    pairs = []
    for r in ns:
        k = (r["family"], r["m"], r["n"], r["seed"])
        s = [x for x in cg if (x["family"], x["m"], x["n"], x["seed"]) == k]
        if s:
            pairs.append((s[0], r))
    NUM["E4_stab_pairs"] = len(pairs)
    NUM["E4_stab_solved"] = [int(sum(solved(a) for a, b in pairs)), int(sum(solved(b) for a, b in pairs))]
    NUM["E4_stab_iters_median"] = [float(np.median([a["iters"] for a, b in pairs])) if pairs else None,
                                   float(np.median([b["iters"] for a, b in pairs])) if pairs else None]
    NUM["E4_stab_time_sgm"] = [sgm([a["time"] for a, b in pairs]) if pairs else None,
                               sgm([b["time"] for a, b in pairs]) if pairs else None]
    NUM["E4_flags"] = [r.get("flags") for r in cg if r.get("flags")]


def tab_e6():
    T6 = load("E6T")
    M6 = load("E6M")
    lines = []
    for m in (8, 10, 12, 14):
        for n in (50, 100):
            a = [r for r in T6 if r["m"] == m and r["n"] == n]
            b = [r for r in M6 if r["m"] == m and r["n"] == n]
            cells = [str(m), str(n), f"{a[0]['K']:,}".replace(",", "{,}") if a else "--",
                     fmt_t(np.median([r["time"] for r in a])) if a else "--",
                     f"{sum(solved(r) for r in b)}/{len(b)}" if b else "--",
                     fmt_t(sgm([ptime(r) for r in b])) if b else "--"]
            lines.append(" & ".join(cells) + r" \\")
    write("tabS_e6.tex", lines)
    if T6:
        NUM["E6_td_max"] = max(r["time"] for r in T6)
        NUM["E6_td_med_14_100"] = float(np.median([r["time"] for r in T6 if r["m"] == 14 and r["n"] == 100]))
    if M6:
        NUM["E6_ll_solved"] = [int(sum(solved(r) for r in M6)), len(M6)]


def validation():
    p = os.path.join(ROOT, "results", "validation.json")
    if os.path.exists(p):
        v = json.load(open(p))
        NUM["validation"] = dict(comparisons=v["comparisons"], instances=v["instances"],
                                 mismatches=len(v["mismatches"]), counts=v["counts"])
        c = v["counts"]
        names = list(c)
        half = (len(names) + 1) // 2
        lines = [r"\begin{tabular}{@{}lr lr@{}}", r"\toprule", r"Method & Comparisons & Method & Comparisons\\", r"\midrule"]
        for i in range(half):
            a = names[i]
            b = names[i + half] if i + half < len(names) else None
            lines.append(f"{a} & {c[a]} & " + (f"{b} & {c[b]}" if b else "& ") + r" \\")
        lines += [r"\midrule", f"Total & {v['comparisons']} & Mismatches & {len(v['mismatches'])}" + r" \\", r"\bottomrule", r"\end{tabular}"]
        write("tabS_validation.tex", lines)



def emit_macros():
    """LaTeX macros for numbers quoted in the manuscript, supplement and letter."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("rx", os.path.join(ROOT, "scripts", "run_experiments.py"))
    rx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rx)
    J = {e: rx.jobs(e) for e in ("E1T", "E1M", "E1L", "E2", "E3T", "E3M", "E4", "E6T", "E6M")}
    big = lambda x: f"{x:,}".replace(",", "{,}")
    m = {}
    m["nEoneT"] = big(len(J["E1T"]))
    m["nEoneMmatched"] = big(sum(j["n"] <= 50 for j in J["E1M"]))
    m["nEoneMll"] = big(sum(j["n"] > 50 for j in J["E1M"]))
    m["nEoneL"] = big(len(J["E1L"]))
    m["nEtwoA"] = big(sum(j["n"] <= 50 for j in J["E2"]))
    m["nEtwoB"] = big(sum(j["n"] > 50 for j in J["E2"]))
    m["nEthreeT"] = big(len(J["E3T"]))
    m["nEthreeM"] = big(len(J["E3M"]))
    m["nEfour"] = big(sum(j["method"] == "CG" for j in J["E4"]))
    m["nEfourNS"] = big(sum(j["method"] == "CG-nostab" for j in J["E4"]))
    m["nEsixT"] = big(len(J["E6T"]))
    m["nEsixM"] = big(len(J["E6M"]))
    m["nRunsTotal"] = big(sum(len(v) for v in J.values()))
    v = NUM.get("validation", {})
    m["valComparisons"] = big(v.get("comparisons", 0))
    m["valInstances"] = big(v.get("instances", 0))
    m["valGridInstances"] = big(192)
    if "td_count" in NUM:
        m["tdCount"] = big(NUM["td_count"])
        m["tdMaxK"] = big(NUM["td_max_K"])
        m["tdMaxTime"] = f"{NUM['td_max_time']:.2f}"
        sl = list(NUM["td_slope"].values())
        m["tdSlopeMin"] = f"{min(sl):.2f}"
        m["tdSlopeMax"] = f"{max(sl):.2f}"
        m["hUmin"] = f"{100 * NUM['h_screen_U_min_share']:.0f}\\%"
        m["tdMedLargest"] = f"{NUM['td_med_U8_3200']:.2f}"
        m["tdMenuShare"] = f"{100 * NUM['td_menu_share_median']:.0f}\\%"
        m["tdVsLLfaster"] = big(NUM["td_vs_ll"][1])
        m["tdVsLLpairs"] = big(NUM["td_vs_ll"][0])
        m["tdDominated"] = big(NUM["td_dominated_attacked"])
    if NUM.get("E3_tdzs_max") is not None:
        m["EthreeTDmax"] = f"{NUM['E3_tdzs_max']:.1f}"
    if NUM.get("E6_td_med_14_100") is not None:
        m["EsixTDmax"] = f"{NUM['E6_td_med_14_100']:.1f}"
        m["hHmedian"] = f"{100 * NUM['h_screen_H_median_share']:.0f}\\%"
    if "matched_instances" in NUM:
        m["matchedInstances"] = big(NUM["matched_instances"])
    with open(os.path.join(TAB, "numbers.tex"), "w") as f:
        for k, val in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{val}}}\n")


def main():
    os.makedirs(TAB, exist_ok=True)
    for build in (
        tab_td, tab_matched, profile_data, tab_large_ll, tab_side,
        tab_zero_sum, tab_cg, tab_e6, validation,
    ):
        build()
    emit_macros()
    with open(os.path.join(TAB, "numbers.json"), "w") as f:
        json.dump(NUM, f, indent=1, default=float)
    print(json.dumps(NUM, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
