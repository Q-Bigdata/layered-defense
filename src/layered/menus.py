"""Local configuration menus and their Pareto frontiers.

A menu lists, for every target, its admissible technology portfolios
(configurations) with integer cost, success probability p, attacker utility a
and defender loss b.  All menus of an instance are stored in flat arrays
sorted by target, so that every step below is vectorized.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .instance import Instance, scores


@dataclass
class Menus:
    tid: np.ndarray     # (K,) target of each configuration
    mask: np.ndarray    # (K,) bitmask of deployed layers
    cost: np.ndarray    # (K,) int64 cost
    p: np.ndarray       # (K,) success probability
    a: np.ndarray       # (K,) attacker utility P + (A - P) p
    b: np.ndarray       # (K,) defender loss F + (D - F) p
    start: np.ndarray   # (n + 1,) offsets of each target's block

    @property
    def K(self):
        return len(self.tid)

    def bits(self, k, m):
        return ((self.mask[k] >> np.arange(m)) & 1).astype(np.int8)


def _submasks(pattern: int, m: int):
    """All submasks of ``pattern`` (as int64), with the applicable positions."""
    pos = [l for l in range(m) if (pattern >> l) & 1]
    k = len(pos)
    idx = np.arange(2 ** k, dtype=np.int64)
    masks = np.zeros(2 ** k, dtype=np.int64)
    for j, l in enumerate(pos):
        masks |= ((idx >> j) & 1) << l
    return pos, masks


def build_menus(inst: Instance, allowed=None) -> Menus:
    """Enumerate every subset of each target's applicable layers.

    ``allowed`` optionally maps (t, masks) -> bool array to impose local rules
    (precedence, exclusion).  With ``inst.custom_p`` the success probability of
    each configuration comes from that function (correlated layers)."""
    n, m = inst.n, inst.m
    tids, masks, costs, ps = [], [], [], []
    for pattern in np.unique(inst.app_mask):
        G = np.flatnonzero(inst.app_mask == pattern)
        pos, sm = _submasks(int(pattern), m)
        if inst.custom_p is None:
            p = np.repeat(inst.V[G][:, None], len(sm), axis=1)
            for l in pos:                       # same operation order as target_p
                on = ((sm >> l) & 1).astype(bool)
                p = p * np.where(on[None, :], inst.surv[G, l][:, None], 1.0)
        else:
            p = np.vstack([inst.custom_p(int(t), sm) for t in G])
        bitsmat = ((sm[:, None] >> np.arange(m)) & 1).astype(np.int64)    # (k, m)
        cst = inst.c[G] @ bitsmat.T                                       # (|G|, k) exact ints
        tids.append(np.repeat(G, len(sm)))
        masks.append(np.tile(sm, len(G)))
        costs.append(cst.ravel())
        ps.append(p.ravel())
    tid = np.concatenate(tids)
    mask = np.concatenate(masks)
    cost = np.concatenate(costs).astype(np.int64)
    p = np.concatenate(ps)
    if allowed is not None:
        keep = np.ones(len(tid), bool)
        for t in range(n):
            sel = np.flatnonzero(tid == t)
            keep[sel] = allowed(t, mask[sel])
        tid, mask, cost, p = tid[keep], mask[keep], cost[keep], p[keep]
    o = np.argsort(tid, kind="stable")
    tid, mask, cost, p = tid[o], mask[o], cost[o], p[o]
    a, b = scores(inst, p, tid)
    start = np.searchsorted(tid, np.arange(n + 1))
    if np.any(np.diff(start) == 0):
        raise ValueError("some target has an empty menu")
    return Menus(tid, mask, cost, p, a, b, start)


@dataclass
class Frontier:
    """Pareto frontier of every target in (attacker utility, cost).

    Within a target the points are sorted by a ascending and cost strictly
    decreasing.  A configuration is kept iff no other configuration of the
    same target is at most as expensive and at most as attractive, with at
    least one strict (one representative is kept among exact duplicates)."""
    idx: np.ndarray     # (Kf,) indices into the menus
    tid: np.ndarray
    a: np.ndarray
    cost: np.ndarray
    start: np.ndarray   # (n + 1,)


def frontier(M: Menus, n: int) -> Frontier:
    o = np.lexsort((M.cost, M.a, M.tid))        # by target, then a asc, then cost asc
    tid, cost = M.tid[o], M.cost[o]
    big = int(cost.max()) + 1 if len(cost) else 1
    key = cost - tid.astype(np.int64) * big      # later targets have smaller keys
    run = np.minimum.accumulate(key)
    prev = np.concatenate([[np.iinfo(np.int64).max], run[:-1]])
    keep = key < prev                            # strictly cheaper than every earlier point
    idx = o[keep]
    ft = M.tid[idx]
    start = np.searchsorted(ft, np.arange(n + 1))
    return Frontier(idx, ft, M.a[idx], M.cost[idx], start)


def lookup_le(F: Frontier, t: np.ndarray, theta: np.ndarray):
    """For each pair (t_i, theta_i): position in F of the last frontier point
    of t_i with a <= theta_i, or -1 if none.  O((Kf + q) log(Kf + q))."""
    q = len(t)
    keys_t = np.concatenate([F.tid, t])
    keys_a = np.concatenate([F.a, theta])
    typ = np.concatenate([np.zeros(len(F.tid), np.int8), np.ones(q, np.int8)])
    pos = np.concatenate([np.arange(len(F.tid)), -np.ones(q, np.int64)])
    o = np.lexsort((typ, keys_a, keys_t))       # frontier points before queries on ties
    pos_o = pos[o]
    last = np.maximum.accumulate(np.where(pos_o >= 0, pos_o, -1))
    res = np.empty(q, np.int64)
    qi = np.flatnonzero(typ[o] == 1)
    cand = last[qi]
    qid = o[qi] - len(F.tid)
    ok = (cand >= 0)
    ok[ok] = F.tid[cand[ok]] == t[qid[ok]]
    res[qid] = np.where(ok, cand, -1)
    return res
