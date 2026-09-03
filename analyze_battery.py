#!/usr/bin/env python3
"""Apply the PRE-REGISTERED decision rule (docs/BATTERY-PREREG.md §6) to
battery JSONLs. Written BEFORE any battery data existed (2026-08-18).

PRIMARY: composite boundary failure (loop | zero_tag_runaway), TERSE stratum,
v2-ayot vs official control, Fisher exact one-sided (H1: v2 > control), a=0.05.
Rule order: REFRAME (control terse comp >=6/60) -> COLLAPSE (p<0.05) ->
SHIP DEFENSIBLE (p>=0.05 AND v2 terse comp <=2/60 AND no terse prompt >=2
failures unless control fails same prompt) -> INCONCLUSIVE (one +6-rep terse
extension on v2+control only, then stop).

usage:
  analyze_battery.py --control control.jsonl --v2ayot v2ayot.jsonl \
      [--arm name=file.jsonl ...]      # extra arms, descriptive only
  analyze_battery.py --selftest
"""
import argparse
import json
import sys
from math import comb


def fisher_one_sided(a, na, b, nb):
    """P(X >= a) for arm a/na vs control b/nb under the null (hypergeometric).
    One-sided in the direction 'first arg rate higher'."""
    k = a + b
    n = na + nb
    p = 0.0
    for x in range(a, min(k, na) + 1):
        p += comb(na, x) * comb(nb, k - x) / comb(n, k)
    return p


def load(path, split="all"):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if split != "all":
        rows = [r for r in rows if r.get("split") == split]
    usable = [r for r in rows if r.get("category") != "error"]
    errors = len(rows) - len(usable)
    return usable, errors


def stratum(rows, family=None):
    if family:
        rows = [r for r in rows if r["family"] == family]
    comp = sum(1 for r in rows if r.get("composite"))
    return comp, len(rows)


def by_prompt_composite(rows, family="terse"):
    d = {}
    for r in rows:
        if r["family"] != family:
            continue
        d.setdefault(r["prompt_id"], [0, 0])
        d[r["prompt_id"]][1] += 1
        if r.get("composite"):
            d[r["prompt_id"]][0] += 1
    return d


def decide(control_rows, v2_rows):
    cc, cn = stratum(control_rows, "terse")
    vc, vn = stratum(v2_rows, "terse")
    p = fisher_one_sided(vc, vn, cc, cn)
    ctrl_p = by_prompt_composite(control_rows)
    v2_p = by_prompt_composite(v2_rows)
    # prompt-level robustness: prompts with >=1 composite failure
    ctrl_bad = sum(1 for v in ctrl_p.values() if v[0] >= 1)
    v2_bad = sum(1 for v in v2_p.values() if v[0] >= 1)
    p_prompt = fisher_one_sided(v2_bad, len(v2_p), ctrl_bad, len(ctrl_p))

    # rule-3 guard (prereg §6.3, added pre-data 2026-08-18): eos_in_think
    # excess on the terse stratum blocks SHIP even at composite 0
    ce = sum(1 for r in control_rows
             if r["family"] == "terse" and r.get("category") == "eos_in_think")
    ve = sum(1 for r in v2_rows
             if r["family"] == "terse" and r.get("category") == "eos_in_think")
    p_eit = fisher_one_sided(ve, vn, ce, cn)
    # rule-3 conjunct (prereg §6.3, added pre-arm-4 on external review):
    # terse NON-CLEAN rate — per-category guards do not compose
    cnc = sum(1 for r in control_rows
              if r["family"] == "terse" and r.get("category") != "clean")
    vnc = sum(1 for r in v2_rows
              if r["family"] == "terse" and r.get("category") != "clean")
    p_nc = fisher_one_sided(vnc, vn, cnc, cn)

    lines = [
        f"control terse composite: {cc}/{cn}",
        f"v2-ayot terse composite: {vc}/{vn}",
        f"primary Fisher one-sided (v2 > control): p = {p:.4f}",
        f"prompt-level: v2 {v2_bad}/{len(v2_p)} vs control {ctrl_bad}/{len(ctrl_p)} "
        f"prompts with >=1 failure, p = {p_prompt:.4f}",
        f"eos_in_think terse: v2 {ve}/{vn} vs control {ce}/{cn}, p = {p_eit:.4f}",
        f"non-clean terse:    v2 {vnc}/{vn} vs control {cnc}/{cn}, p = {p_nc:.4f}",
    ]
    # Rule 1: REFRAME — scale threshold to control n (6/60 pre-registered)
    if cc / max(cn, 1) >= 6 / 60:
        return "REFRAME", lines + [
            f"rule 1: control terse composite {cc}/{cn} >= 10% — defect is not "
            "ours; battery void for ship purposes"]
    # Rule 2: COLLAPSE
    if p < 0.05:
        return "COLLAPSE", lines + [
            "rule 2: primary p < 0.05 — ship premise collapses; 4th cell urgent"]
    # Rule 3: SHIP DEFENSIBLE — rate-scaled (2/60) so the extension reuses this
    # offender threshold is the RATE 2/6 (prereg §6.4 clarification):
    # v[0]/v[1] >= 1/3, integer-exact
    offenders = {pid: v for pid, v in v2_p.items()
                 if 3 * v[0] >= v[1] and v[0] >= 2
                 and ctrl_p.get(pid, [0, 0])[0] == 0}
    if vc / max(vn, 1) <= 2 / 60 and not offenders and p_eit >= 0.05 \
            and p_nc >= 0.05:
        return "SHIP DEFENSIBLE", lines + [
            "rule 3: p >= 0.05, v2 terse composite <= 2/60-equivalent, no "
            "uncontrolled per-prompt recurrence, no eos_in_think excess, "
            "no non-clean excess"]
    reasons = []
    if vc / max(vn, 1) > 2 / 60:
        reasons.append(f"v2 terse composite {vc}/{vn} > 2/60-equivalent")
    if p_eit < 0.05:
        reasons.append(f"eos_in_think excess: v2 {ve}/{vn} vs control {ce}/{cn} "
                       f"(p = {p_eit:.4f})")
    if p_nc < 0.05:
        reasons.append(f"non-clean excess: v2 {vnc}/{vn} vs control {cnc}/{cn} "
                       f"(p = {p_nc:.4f})")
    for pid, v in offenders.items():
        reasons.append(f"prompt {pid} has {v[0]}/{v[1]} failures, control 0")
    return "INCONCLUSIVE", lines + [
        "rule 4: " + "; ".join(reasons),
        "-> run the ONE pre-registered extension: +6 reps on all terse "
        "prompts, v2-ayot and control arms only, pool, re-apply rules 2-3"]


def quantiles(vals):
    if not vals:
        return "n/a"
    s = sorted(vals)
    return (f"min {s[0]} / med {s[len(s)//2]} / max {s[-1]}")


def descriptive(name, rows, errors):
    print(f"\n--- {name} (errors excluded: {errors}) ---")
    for fam in ("terse", "short_qa", "open"):
        c, n = stratum(rows, fam)
        if n:
            print(f"  {fam:9s} composite {c}/{n}")
    c, n = stratum(rows)
    print(f"  {'POOLED':9s} composite {c}/{n}")
    bp = by_prompt_composite(rows)
    bad = {k: v for k, v in sorted(bp.items()) if v[0]}
    print(f"  terse prompts with failures: {bad if bad else 'none'}")
    # secondary tables (external review item 5): the terse strata are where
    # the decision lives, so length behaviour there is worth a line each.
    # Named informative sub-stratum from the pilot: numeric-answer prompts.
    informative = {"T1", "T2", "T3", "T5", "T10"}
    terse = [r for r in rows if r["family"] == "terse"]
    inf = [r for r in terse if r["prompt_id"] in informative]
    ci, ni = (sum(1 for r in inf if r.get("composite")), len(inf))
    ncl = sum(1 for r in terse if r.get("category") != "clean")
    print(f"  informative sub-stratum (T1/T2/T3/T5/T10) composite: {ci}/{ni}")
    print(f"  terse non-clean: {ncl}/{len(terse)}")
    toks = [r["completion_tokens"] for r in terse if "completion_tokens" in r]
    print(f"  terse completion_tokens: {quantiles(toks)}")
    regions = [len(r["text"].split("</think>", 1)[1].strip()) for r in terse
               if r.get("category") == "clean" and "</think>" in r.get("text", "")]
    print(f"  terse clean answer-region chars: {quantiles(regions)}")


def selftest():
    fails = []

    def mk(comp_by_prompt, reps=6):
        rows = []
        for pid, k in comp_by_prompt.items():
            for i in range(reps):
                rows.append({"prompt_id": pid, "family": "terse",
                             "category": "loop" if i < k else "clean",
                             "composite": i < k})
        return rows

    tprompts = {f"T{i}": 0 for i in range(1, 11)}

    def check(name, got, want):
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'} {name}: {got} (want {want})")
        if not ok:
            fails.append(name)

    # Fisher spot-checks against values computed independently in the prereg
    check("fisher 5/60 vs 0/60", round(fisher_one_sided(5, 60, 0, 60), 4), 0.0287)
    check("fisher 4/60 vs 0/60", round(fisher_one_sided(4, 60, 0, 60), 4), 0.0594)
    # §18's headline: loops v2 0/36 vs noldlq 7/36 (direction: noldlq worse)
    check("fisher §18 reproduction", round(fisher_one_sided(7, 36, 0, 36), 4), 0.0057)

    ctrl0 = mk(dict(tprompts))
    check("ship at v2 0/60", decide(ctrl0, mk(dict(tprompts)))[0], "SHIP DEFENSIBLE")
    v2_1 = mk({**tprompts, "T3": 1})
    check("ship at v2 1/60 spread", decide(ctrl0, v2_1)[0], "SHIP DEFENSIBLE")
    v2_2same = mk({**tprompts, "T3": 2})
    check("inconclusive at 2-on-one-prompt", decide(ctrl0, v2_2same)[0], "INCONCLUSIVE")
    v2_5 = mk({**tprompts, "T1": 2, "T3": 1, "T5": 1, "T7": 1})
    check("collapse at v2 5/60", decide(ctrl0, v2_5)[0], "COLLAPSE")
    v2_3 = mk({**tprompts, "T1": 1, "T3": 1, "T5": 1})
    check("inconclusive at v2 3/60", decide(ctrl0, v2_3)[0], "INCONCLUSIVE")
    ctrl6 = mk({**tprompts, "T1": 3, "T2": 3})
    check("reframe at control 6/60", decide(ctrl6, mk(dict(tprompts)))[0], "REFRAME")
    # control fails same prompt -> v2 2-on-that-prompt does not block ship
    ctrl_t3 = mk({**tprompts, "T3": 1})
    check("controlled recurrence ships", decide(ctrl_t3, v2_2same)[0], "SHIP DEFENSIBLE")
    # rule-3 guard: eos_in_think excess blocks ship even at composite 0
    v2_eit = mk(dict(tprompts))
    for i, r in enumerate(v2_eit):
        if i < 6:
            r["category"] = "eos_in_think"
            r["composite"] = False
    check("eit excess blocks ship", decide(ctrl0, v2_eit)[0], "INCONCLUSIVE")
    v2_eit1 = mk(dict(tprompts))
    v2_eit1[0]["category"] = "eos_in_think"
    check("single eit still ships", decide(ctrl0, v2_eit1)[0], "SHIP DEFENSIBLE")

    def recat(rows, spec):
        # spec: list of (count, category, composite) applied to successive rows
        i = 0
        for count, cat, comp in spec:
            for _ in range(count):
                rows[i]["category"] = cat
                rows[i]["composite"] = comp
                i += 1
        return rows

    # reviewer Scenario A: 2 loops (different prompts) + 4 eit + 4 verbose
    # -> composite 2/60 passes every per-category clause, but non-clean 10/60
    # vs 0/60 must block ship
    v2_a = mk(dict(tprompts))
    v2_a[0]["category"] = "loop"; v2_a[0]["composite"] = True       # T1 rep0
    v2_a[6]["category"] = "loop"; v2_a[6]["composite"] = True       # T2 rep0
    recat([r for r in v2_a if not r["composite"]],
          [(4, "eos_in_think", False), (4, "verbose", False)])
    check("scenario A blocked (non-clean)", decide(ctrl0, v2_a)[0], "INCONCLUSIVE")
    # reviewer Scenario B: all verbose, composite 0 — must block ship
    v2_b = recat(mk(dict(tprompts)), [(60, "verbose", False)])
    check("scenario B blocked (all-verbose)", decide(ctrl0, v2_b)[0], "INCONCLUSIVE")
    # offender threshold is a rate: 2/12 on one prompt is NOT an offender
    v2_ext = mk({**tprompts, "T3": 2}, reps=12)
    check("extension rate-scaled offender", decide(mk(dict(tprompts), reps=12), v2_ext)[0],
          "SHIP DEFENSIBLE")

    # control-relative summary: arm 2/60 terse vs control 0/60 -> delta 0.0333
    sj = summary_json(mk(dict(tprompts)), mk({**tprompts, "T3": 2}),
                      "arm", "control")
    check("summary delta terse", sj["strata"]["terse"]["delta_rate"], 0.0333)
    check("summary arm composite", sj["strata"]["terse"]["arm"]["composite"], 2)
    check("summary control composite", sj["strata"]["terse"]["control"]["composite"], 0)
    # split is stamped into the summary; load() filters by split
    check("summary stamps split", summary_json([], [], "a", "c", split="score")["split"], "score")
    rows=[{"prompt_id":"T1","family":"terse","split":"generate","category":"clean"},
          {"prompt_id":"T2","family":"terse","split":"score","category":"clean"}]
    import tempfile, os as _os
    tf=tempfile.NamedTemporaryFile("w",suffix=".jsonl",delete=False)
    tf.write("\n".join(json.dumps(r) for r in rows)); tf.close()
    check("load filters to score half", load(tf.name,"score")[0][0]["prompt_id"], "T2")
    check("load all keeps both", len(load(tf.name,"all")[0]), 2)
    _os.unlink(tf.name)

    print(f"\nselftest: {'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)}")
    return 1 if fails else 0


def read_manifest(jsonl_path):
    mp = jsonl_path.rsplit(".jsonl", 1)[0] + ".manifest.json"
    try:
        with open(mp) as f:
            return json.load(f)
    except Exception:
        return None


def summary_json(control_rows, arm_rows, arm_name, control_name,
                 arm_manifest=None, control_manifest=None, split="all"):
    """Control-RELATIVE machine-readable summary (general, not the ship rule).

    A battery score is only meaningful against a BF16 control measured on the
    same stack/session, so every stratum is reported as arm, control, and their
    delta — never an absolute count alone. Scorer + prompt-set provenance is
    carried from the arm/control manifests and a comparability flag is set, so
    two numbers are never silently compared across scorer versions or stacks."""
    def strat(rows, fam):
        c, n = stratum(rows, fam)
        return {"composite": c, "n": n, "rate": round(c / n, 4) if n else None}
    am, cm = arm_manifest or {}, control_manifest or {}
    comparable = None
    if arm_manifest and control_manifest:
        comparable = (am.get("scorer_version") == cm.get("scorer_version")
                      and am.get("promptset_sha") == cm.get("promptset_sha"))
    out = {"arm": arm_name, "control": control_name, "split": split,
           "scorer_version": am.get("scorer_version"),
           "promptset_sha": am.get("promptset_sha"),
           "arm_serve": am.get("serve"), "control_serve": cm.get("serve"),
           "comparable": comparable, "strata": {}}
    for fam in ("terse", "short_qa", "open", None):
        a, c = strat(arm_rows, fam), strat(control_rows, fam)
        delta = (round(a["rate"] - c["rate"], 4)
                 if a["rate"] is not None and c["rate"] is not None else None)
        out["strata"][fam or "POOLED"] = {"arm": a, "control": c,
                                          "delta_rate": delta}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control")
    ap.add_argument("--v2ayot")
    ap.add_argument("--arm", action="append", default=[], metavar="name=file")
    ap.add_argument("--json-out", metavar="PATH",
                    help="write a control-relative JSON summary (arm vs "
                         "control delta per stratum, with provenance)")
    ap.add_argument("--split", choices=["generate", "score", "all"], default="all",
                    help="restrict to a disjoint prompt partition: 'score' reads "
                         "the held-out verdict, 'generate' the development half")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if not args.control or not args.v2ayot:
        ap.error("--control and --v2ayot required unless --selftest")
    ctrl, ce = load(args.control, args.split)
    v2, ve = load(args.v2ayot, args.split)
    if ce > 2 or ve > 2:
        sys.exit(f"FATAL: >2 transport errors (control {ce}, v2 {ve}) — "
                 "prereg voids the arm; re-run it. No verdict is printed.")
    expect_terse = 5 if args.split in ("generate", "score") else 10
    for name, rows in (("control", ctrl), ("v2ayot", v2)):
        terse_prompts = {r["prompt_id"] for r in rows if r["family"] == "terse"}
        if len(terse_prompts) != expect_terse:
            sys.exit(f"FATAL: {name} has {len(terse_prompts)} terse prompts, "
                     f"expected {expect_terse} (--split {args.split}) — "
                     "denominator would silently shrink")
        # seed-collapse guard: all reps byte-identical on many prompts
        dup = 0
        texts = {}
        for r in rows:
            texts.setdefault(r["prompt_id"], set()).add(r.get("text", ""))
        dup = sum(1 for s in texts.values() if len(s) == 1)
        if dup >= 10:
            sys.exit(f"FATAL: {name}: {dup}/30 prompts have byte-identical "
                     "reps — sampling looks seeded; n is not what it claims")
        if dup:
            print(f"note: {name}: {dup} prompt(s) with all-identical reps "
                  "(plausible for low-entropy short answers)")
    descriptive("official-control", ctrl, ce)
    descriptive("v2-ayot", v2, ve)
    for spec in args.arm:
        name, _, path = spec.partition("=")
        rows, errs = load(path, args.split)
        descriptive(name, rows, errs)
    if args.json_out:
        s = summary_json(ctrl, v2, "v2ayot", "official-control",
                         read_manifest(args.v2ayot), read_manifest(args.control),
                         args.split)
        with open(args.json_out, "w") as f:
            json.dump(s, f, indent=2)
        comp = s["comparable"]
        print(f"\ncontrol-relative summary ({args.split}) -> {args.json_out}"
              + ("" if comp is None else f"  (comparable={comp})"))
    if args.split == "all":
        verdict, lines = decide(ctrl, v2)
        print("\n=== PRE-REGISTERED DECISION ===")
        for l in lines:
            print("  " + l)
        print(f"  VERDICT: {verdict}")
    else:
        print(f"\n(--split {args.split}: the pre-registered ship rule is defined on "
              "the full set; read the held-out verdict from the control-relative "
              "summary above.)")


if __name__ == "__main__":
    main()
