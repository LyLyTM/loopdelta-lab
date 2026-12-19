"""Benchmarks for loopdelta-lab. Run: python benchmarks/bench_loopdelta.py

Default regime (unless a table varies it): L=4 loops, d=32, vocab=32,
256 calibration / 256 eval tokens, sensitivities s=(4,2,1,0.5), residual
scales (0.55,0.45,0.38,0.32) relative to anchor scale 1, lognormal channel
scales (spread 0.7), AR(1) residual correlation phi=0.5 across loops,
budget B=10 bits total over anchor+4 residuals (2.5 bits/loop average),
per-channel asymmetric uniform quantization, scales fit on calibration.
KL is softmax(Z)||softmax(Z_hat) on held-out tokens.
"""
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loopdelta_lab.core import (Problem, allocations, choose_by_proxy,
                                equal_allocation, estimate_sens,
                                evaluate_methods, greedy_by_proxy,
                                independent_kl, make_problem, oracle,
                                spearman, tables)

B = 10


def mode_alloc(allocs):
    return Counter(allocs).most_common(1)[0][0]


def regret(kl, best):
    return 100.0 * (kl / best - 1.0)


def table1_default():
    print("\n== 1. Default regime: allocators (12 seeds) ==")
    names = ["equal", "unweighted_rel", "unweighted_abs", "loopdelta_true",
             "loopdelta", "loopdelta_abs", "greedy", "oracle_cal",
             "oracle_eval", "independent"]
    agg = {n: {"kl": [], "alloc": [], "match": 0} for n in names}
    for seed in range(12):
        r = evaluate_methods(make_problem(seed=seed), B)
        for n in names:
            agg[n]["kl"].append(r[n]["kl"])
            agg[n]["alloc"].append(r[n]["alloc"])
            agg[n]["match"] += r[n]["alloc"] == r["oracle_cal"]["alloc"]
    best = np.mean(agg["oracle_eval"]["kl"])
    print(f"{'method':<16}{'KL':>9}{'regret%':>9}{'matchCal%':>11}  mode alloc")
    for n in names:
        kl = np.mean(agg[n]["kl"])
        print(f"{n:<16}{kl:>9.5f}{regret(kl, best):>9.1f}"
              f"{100*agg[n]['match']/12:>11.0f}  {mode_alloc(agg[n]['alloc'])}")


def table2_transfers():
    print("\n== 2. One-bit transfers (6 seeds, mean KL change %) ==")
    for base in [(2, 2, 2, 2, 2), (4, 2, 2, 1, 1), (3, 3, 2, 2, 0)]:
        ch = {("a->l", l): [] for l in range(4)}
        ch.update({("l->a", l): [] for l in range(4)})
        for seed in range(6):
            ev = tables(make_problem(seed=seed), "eval")
            k0 = ev.kl(base)
            for l in range(4):
                a = list(base); a[0] -= 1; a[l + 1] += 1
                if a[0] >= 0:
                    ch[("a->l", l)].append(100 * (ev.kl(tuple(a)) / k0 - 1))
                a = list(base); a[0] += 1; a[l + 1] -= 1
                if a[l + 1] >= 0:
                    ch[("l->a", l)].append(100 * (ev.kl(tuple(a)) / k0 - 1))
        print(f"base {base}: " + "  ".join(
            f"{k[0]}{k[1]} {np.mean(v):+.1f}%" for k, v in ch.items() if v))


def table3_sens_profiles():
    print("\n== 3. Sensitivity profiles (6 seeds) ==")
    profiles = {
        "uniform": (1, 1, 1, 1), "early": (8, 4, 2, 1),
        "late": (1, 2, 4, 8), "middle": (1, 4, 4, 1),
        "U": (4, 1, 1, 4), "one-hot0": (16, 0.25, 0.25, 0.25),
    }
    for name, sens in profiles.items():
        rows = {n: [] for n in ("equal", "unweighted_rel", "loopdelta",
                                "oracle_eval")}
        allocs, match = [], 0
        for seed in range(6):
            r = evaluate_methods(make_problem(seed=seed, sens=sens), B)
            for n in rows:
                rows[n].append(r[n]["kl"])
            allocs.append(r["oracle_eval"]["alloc"])
            match += r["loopdelta"]["alloc"] == r["oracle_cal"]["alloc"]
        best = np.mean(rows["oracle_eval"])
        print(f"{name:<10} oracle {mode_alloc(allocs)} KL {best:.5f} | "
              f"equal {regret(np.mean(rows['equal']), best):+.0f}% "
              f"unw {regret(np.mean(rows['unweighted_rel']), best):+.0f}% "
              f"LD {regret(np.mean(rows['loopdelta']), best):+.1f}% "
              f"match {match}/6")


def table4_budget():
    print("\n== 4. Budget sweep (6 seeds) ==")
    probs = [make_problem(seed=s) for s in range(6)]
    for budget in (5, 7, 9, 10, 11, 13, 15):
        kls = {n: [] for n in ("equal", "loopdelta", "oracle_eval",
                               "independent")}
        match = 0
        for p in probs:
            r = evaluate_methods(p, budget)
            for n in kls:
                kls[n].append(r[n]["kl"])
            match += r["loopdelta"]["alloc"] == r["oracle_cal"]["alloc"]
        m = {n: np.mean(v) for n, v in kls.items()}
        print(f"B={budget:>2} equal {m['equal']:.5f} LD {m['loopdelta']:.5f} "
              f"oracle {m['oracle_eval']:.5f} indep {m['independent']:.5f} "
              f"LD regret {regret(m['loopdelta'], m['oracle_eval']):+.1f}% "
              f"match {match}/6")


def table5_resid_profiles():
    print("\n== 5. Residual scale profiles (6 seeds) ==")
    profiles = {
        "tiny .15": (0.15,) * 4, "flat .45": (0.45,) * 4,
        "decay": (0.55, 0.45, 0.38, 0.32),
        "steep": (0.8, 0.5, 0.3, 0.18), "grow": (0.25, 0.35, 0.45, 0.6),
        "huge .9": (0.9,) * 4, "huge 1.5": (1.5,) * 4,
    }
    for name, rs in profiles.items():
        rows = {n: [] for n in ("equal", "loopdelta", "oracle_eval",
                                "independent")}
        allocs = []
        for seed in range(6):
            r = evaluate_methods(make_problem(seed=seed, resid_scales=rs), B)
            for n in rows:
                rows[n].append(r[n]["kl"])
            allocs.append(r["oracle_eval"]["alloc"])
        m = {n: np.mean(v) for n, v in rows.items()}
        print(f"{name:<10} oracle {mode_alloc(allocs)} KL {m['oracle_eval']:.5f} "
              f"LD {regret(m['loopdelta'], m['oracle_eval']):+.1f}% "
              f"equal {regret(m['equal'], m['oracle_eval']):+.0f}% "
              f"indep/oracle {m['independent']/m['oracle_eval']:.2f}x")


def table6_anchor_kind():
    print("\n== 6. Anchor definition (6 seeds) ==")
    for kind in ("mean", "first", "weighted"):
        for sens_name, sens in (("early-sens", (4, 2, 1, 0.5)),
                                ("late-sens", (0.5, 1, 2, 4))):
            rows = {n: [] for n in ("loopdelta", "oracle_eval")}
            allocs = []
            for seed in range(6):
                r = evaluate_methods(make_problem(
                    seed=seed, anchor_kind=kind, sens=sens), B)
                for n in rows:
                    rows[n].append(r[n]["kl"])
                allocs.append(r["oracle_eval"]["alloc"])
            print(f"{kind:<9}{sens_name:<11} oracle {mode_alloc(allocs)} "
                  f"KL {np.mean(rows['oracle_eval']):.5f} "
                  f"LD {np.mean(rows['loopdelta']):.5f}")


def table7_closed_open():
    print("\n== 7. Closed-loop vs open-loop residual (6 seeds) ==")
    for closed in (True, False):
        rows = {n: [] for n in ("equal", "loopdelta", "oracle_eval")}
        allocs = []
        for seed in range(6):
            r = evaluate_methods(make_problem(seed=seed,
                                              closed_loop=closed), B)
            for n in rows:
                rows[n].append(r[n]["kl"])
            allocs.append(r["oracle_eval"]["alloc"])
        m = {n: np.mean(v) for n, v in rows.items()}
        print(f"{'closed' if closed else 'open':<7} oracle {mode_alloc(allocs)} "
              f"KL {m['oracle_eval']:.5f} LD regret "
              f"{regret(m['loopdelta'], m['oracle_eval']):+.1f}% "
              f"equal {m['equal']:.5f}")


def table8_sens_estimation():
    print("\n== 8. Sensitivity probe: tokens/draws and head anisotropy ==")
    for n_tok, draws in ((8, 1), (16, 1), (32, 1), (64, 1), (256, 1),
                         (256, 4)):
        errs, regs, match = [], [], 0
        for seed in range(8):
            p = make_problem(seed=seed)
            est = estimate_sens(p, n_tokens=n_tok, draws=draws,
                                seed=1000 + seed)
            errs.append(np.mean(np.abs(np.log(est / p.sens))))
            r = evaluate_methods(p, B, sens_hat=est)
            regs.append(regret(r["loopdelta"]["kl"], r["oracle_eval"]["kl"]))
            match += r["loopdelta"]["alloc"] == r["oracle_cal"]["alloc"]
        print(f"tokens={n_tok:>3} draws={draws}: mean|log ratio| "
              f"{np.mean(errs):.3f} LD regret {np.mean(regs):+.1f}% "
              f"match {match}/8")
    for aniso in (0.0, 1.0, 2.0):
        for structured in (False, True):
            regs, match = [], 0
            for seed in range(8):
                p = make_problem(seed=seed, head_aniso=aniso)
                est = estimate_sens(p, structured=structured)
                r = evaluate_methods(p, B, sens_hat=est)
                regs.append(regret(r["loopdelta"]["kl"],
                                   r["oracle_eval"]["kl"]))
                match += r["loopdelta"]["alloc"] == r["oracle_cal"]["alloc"]
            print(f"head_aniso={aniso} probe={'struct' if structured else 'iso':<6}"
                  f" LD regret {np.mean(regs):+.1f}% match {match}/8")


def table9_proxy_variants():
    print("\n== 9. Proxy variants: Spearman vs true KL over all allocations "
          "(6 seeds) ==")
    variants = {}
    for seed in range(6):
        p = make_problem(seed=seed)
        cal, ev = tables(p, "cal"), tables(p, "eval")
        allocs, kls = ev.kl_all(B)
        s = p.sens
        defs = {
            "s*rel (paper)": (s, "rel"), "s*abs": (s, "abs"),
            "unweighted rel": (np.ones(4), "rel"),
            "unweighted abs": (np.ones(4), "abs"),
            "sqrt(s)*rel": (np.sqrt(s), "rel"), "s^2*rel": (s ** 2, "rel"),
        }
        for name, (w, kind) in defs.items():
            scores = np.array([cal.proxy(a, w, kind) for a in allocs])
            pick = allocs[int(np.argmin(scores))]
            variants.setdefault(name, []).append(
                (spearman(scores, kls), ev.kl(pick) / kls.min()))
        # coupling-blind: residual error read at a fixed anchor precision
        scores = np.array([sum(s[l] * cal.rel[l, 2, a[l + 1]]
                               for l in range(4)) for a in allocs])
        pick = allocs[int(np.argmin(scores))]
        variants.setdefault("s*rel, anchor frozen@2", []).append(
            (spearman(scores, kls), ev.kl(pick) / kls.min()))
    for name, vals in variants.items():
        print(f"{name:<26} spearman {np.mean([v[0] for v in vals]):.3f} "
              f"pick/oracle {np.mean([v[1] for v in vals]):.3f}x")


def table10_greedy():
    print("\n== 10. Greedy vs exhaustive proxy, and swap hill-climbing "
          "(8 seeds) ==")
    rows = {n: [] for n in ("greedy", "greedy+swaps", "equal+swaps",
                            "loopdelta", "oracle_eval")}
    allocs = {n: [] for n in rows}
    swaps_used = []
    for seed in range(8):
        p = make_problem(seed=seed)
        cal, ev = tables(p, "cal"), tables(p, "eval")
        est = estimate_sens(p)

        def hill(start):
            a, used = list(start), 0
            improved = True
            while improved:
                improved = False
                cur = cal.proxy(tuple(a), est, "rel")
                for i in range(5):
                    for j in range(5):
                        if i == j or a[j] == 0 or a[i] >= 6:
                            continue
                        t = list(a); t[i] += 1; t[j] -= 1
                        if cal.proxy(tuple(t), est, "rel") < cur - 1e-12:
                            a, used, improved = t, used + 1, True
                            cur = cal.proxy(tuple(a), est, "rel")
            return tuple(a), used

        g = greedy_by_proxy(p, B, est, "rel")
        gs, used = hill(g)
        es, _ = hill(equal_allocation(B, 5))
        swaps_used.append(used)
        picks = {"greedy": g, "greedy+swaps": gs, "equal+swaps": es,
                 "loopdelta": choose_by_proxy(p, B, est, "rel"),
                 "oracle_eval": oracle(p, B, "eval")[0]}
        for n, a in picks.items():
            rows[n].append(ev.kl(a))
            allocs[n].append(a)
    best = np.mean(rows["oracle_eval"])
    for n in rows:
        print(f"{n:<14} KL {np.mean(rows[n]):.5f} "
              f"regret {regret(np.mean(rows[n]), best):+.1f}% "
              f"mode {mode_alloc(allocs[n])}")
    print(f"mean swaps to fix greedy: {np.mean(swaps_used):.1f}")


def table11_L_sweep():
    print("\n== 11. Number of loops L, budget 2.5 bits/loop (4 seeds) ==")
    for L in (2, 3, 4, 6):
        sens = tuple(4.0 * 0.5 ** l for l in range(L))
        rs = tuple(0.55 * 0.85 ** l for l in range(L))
        budget = int(round(2.5 * L))
        rows = {n: [] for n in ("equal", "loopdelta", "oracle_eval",
                                "independent")}
        allocs = []
        for seed in range(4):
            p = make_problem(seed=seed, L=L, sens=sens, resid_scales=rs,
                             n_cal=192, n_eval=256)
            r = evaluate_methods(p, budget)
            for n in rows:
                rows[n].append(r[n]["kl"])
            allocs.append(r["oracle_eval"]["alloc"])
        m = {n: np.mean(v) for n, v in rows.items()}
        print(f"L={L} B={budget} oracle {mode_alloc(allocs)} "
              f"KL {m['oracle_eval']:.5f} LD regret "
              f"{regret(m['loopdelta'], m['oracle_eval']):+.1f}% "
              f"equal {regret(m['equal'], m['oracle_eval']):+.0f}% "
              f"indep/oracle {m['independent']/m['oracle_eval']:.2f}x")


def table12_shift():
    print("\n== 12. Calibration->eval shift robustness (6 seeds) ==")
    shifts = {
        "none": {},
        "resid x1.5": {"eval_resid_mult": (1.5,) * 4},
        "resid early x2": {"eval_resid_mult": (2.0, 1.5, 1.0, 1.0)},
        "resid late x2": {"eval_resid_mult": (1.0, 1.0, 1.5, 2.0)},
        "sens late x4": {"eval_sens_mult": (1.0, 1.0, 2.0, 4.0)},
        "sens early x4": {"eval_sens_mult": (4.0, 2.0, 1.0, 1.0)},
        "channel shift .5": {"eval_channel_shift": 0.5},
        "channel shift 1": {"eval_channel_shift": 1.0},
    }
    for name, kw in shifts.items():
        regs = {n: [] for n in ("loopdelta", "oracle_cal", "equal")}
        for seed in range(6):
            r = evaluate_methods(make_problem(seed=seed, **kw), B)
            for n in regs:
                regs[n].append(regret(r[n]["kl"], r["oracle_eval"]["kl"]))
        print(f"{name:<18} LD {np.mean(regs['loopdelta']):+.1f}% "
              f"oracle_cal {np.mean(regs['oracle_cal']):+.1f}% "
              f"equal {np.mean(regs['equal']):+.0f}%")


def table13_granularity():
    print("\n== 13. Quantizer granularity x channel spread (6 seeds) ==")
    for spread in (0.0, 0.7, 1.4):
        for gran in ("channel", "group8", "group16", "tensor"):
            rows = {n: [] for n in ("loopdelta", "oracle_eval")}
            allocs = []
            for seed in range(6):
                r = evaluate_methods(make_problem(
                    seed=seed, channel_spread=spread, granularity=gran), B)
                for n in rows:
                    rows[n].append(r[n]["kl"])
                allocs.append(r["oracle_eval"]["alloc"])
            print(f"spread={spread} {gran:<8} oracle {mode_alloc(allocs)} "
                  f"KL {np.mean(rows['oracle_eval']):.5f} LD regret "
                  f"{regret(np.mean(rows['loopdelta']), np.mean(rows['oracle_eval'])):+.1f}%")


def table14_token_groups():
    print("\n== 14. Per-token sensitivity groups: global vs per-group "
          "allocation (6 seeds) ==")
    # Half the tokens are early-loop sensitive, half late-loop.  A single
    # global allocation must compromise; per-group allocations (same budget
    # each, metadata ignored) bound the gain.
    mults = [np.array([3.0, 1.5, 0.67, 1 / 3]),
             np.array([1 / 3, 0.67, 1.5, 3.0])]
    res = {n: [] for n in ("global_LD", "global_oracle", "per_group")}
    for seed in range(6):
        base = make_problem(seed=seed)
        groups = []
        for m in mults:
            g = Problem(X_cal=base.X_cal, X_eval=base.X_eval,
                        heads=[h * np.sqrt(mm)
                               for h, mm in zip(base.heads, m)],
                        sens=base.sens * m)
            groups.append(g)
        est = estimate_sens(base)
        a_ld = choose_by_proxy(base, B, est, "rel")
        allocs, _ = tables(groups[0], "eval").kl_all(B)
        group_kl = [tables(g, "eval").kl_all(B)[1] for g in groups]
        total = sum(group_kl) / 2
        a_or = allocs[int(np.argmin(total))]
        res["global_LD"].append(np.mean([tables(g, "eval").kl(a_ld)
                                         for g in groups]))
        res["global_oracle"].append(total.min())
        res["per_group"].append(np.mean([gk.min() for gk in group_kl]))
    for n, v in res.items():
        print(f"{n:<14} KL {np.mean(v):.5f}")
    print(f"per-group gain vs global oracle: "
          f"{100*(1-np.mean(res['per_group'])/np.mean(res['global_oracle'])):.1f}%")


if __name__ == "__main__":
    t0 = time.time()
    table1_default()
    table2_transfers()
    table3_sens_profiles()
    table4_budget()
    table5_resid_profiles()
    table6_anchor_kind()
    table7_closed_open()
    table8_sens_estimation()
    table9_proxy_variants()
    table10_greedy()
    table11_L_sweep()
    table12_shift()
    table13_granularity()
    table14_token_groups()
    print(f"\ntotal {time.time()-t0:.0f}s")
