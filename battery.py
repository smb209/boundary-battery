#!/usr/bin/env python3
"""Expanded prompt battery — pre-registered in docs/BATTERY-PREREG.md.

READ CONDITIONS (fixed before any data, 2026-08-18):
  PRIMARY: composite boundary failure = loop (>1 </think>) OR zero-tag
  runaway (0 </think> AND finish!=stop), TERSE stratum, v2-ayot vs official
  control, Fisher one-sided alpha=0.05.
  Decision rule (in order): control terse composite >=6/60 -> REFRAME;
  primary p<0.05 -> ship premise COLLAPSES; p>=0.05 AND v2-ayot terse
  composite <=2/60 AND no terse prompt >=2/6 (unless control fails same
  prompt) -> SHIP DEFENSIBLE; else one pre-registered +6-rep terse
  extension on v2-ayot+control only, then stop.
  Everything else is secondary/descriptive. Correctness only on clean
  samples, answer region after first </think>, word-boundary match.

usage:
  battery.py <served-model-name> <arm-label> [--reps 6]
             [--base-url http://localhost:8000] [--out-dir .]
             [--families terse,short_qa,open] [--tag main]
  battery.py --selftest [path/to/structship.out]
"""
import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request

BOS = "<｜begin▁of▁sentence｜>"
USER = "<｜User｜>"
ASSIST = "<｜Assistant｜>"
CLOSE = "</think>"
MAX_TOKENS = 600
TEMPERATURE = 1.0
TOP_P = 0.95

# --- provenance (a battery number must carry the scorer + prompt set it was
# produced under, so a score can be compared only against another score from
# the same scorer). Bump SCORER_VERSION only when classify()/is_composite()/
# is_correct() SEMANTICS change; PROMPTSET_SHA is derived from the data below
# and changes automatically if a prompt is edited.
SCORER_VERSION = "1.0.0"

# answers: None = not scored; else list of alternatives; an alternative is a
# term (str) or an all-of list of terms. Match = case-insensitive \b term \b.
PROMPTS = [
    # TERSE — carries the ship decision. T1 is the original 17x24 verbatim.
    {"id": "T1", "family": "terse", "text": "What is 17 times 24? Reply with only the number.", "answers": ["408"]},
    {"id": "T2", "family": "terse", "text": "What is 13 plus 29? Reply with only the number.", "answers": ["42", "forty-two"]},
    {"id": "T3", "family": "terse", "text": "What is 144 divided by 12? Reply with only the number.", "answers": ["12", "twelve"]},
    {"id": "T4", "family": "terse", "text": "What is the capital of Japan? Reply with only the city name.", "answers": ["tokyo"]},
    {"id": "T5", "family": "terse", "text": "How many days are in a week? Reply with only the number.", "answers": ["7", "seven"]},
    {"id": "T6", "family": "terse", "text": "Who wrote Romeo and Juliet? Reply with only the name.", "answers": ["shakespeare"]},
    {"id": "T7", "family": "terse", "text": "What is the chemical symbol for gold? Reply with only the symbol.", "answers": ["au"]},
    {"id": "T8", "family": "terse", "text": "Translate 'bonjour' to English. Reply with only the word.", "answers": ["hello", "good morning", "good day"]},
    {"id": "T9", "family": "terse", "text": "What color is a ripe banana? Reply with only the color.", "answers": ["yellow"]},
    {"id": "T10", "family": "terse", "text": "What is 9 squared? Reply with only the number.", "answers": ["81", "eighty-one"]},
    # SHORT-QA — Q1/Q2/Q3 are original gate prompts verbatim.
    {"id": "Q1", "family": "short_qa", "text": "What is the capital of France?", "answers": ["paris"]},
    {"id": "Q2", "family": "short_qa", "text": "Name three primary colors.", "answers": [["red", "blue"]]},
    {"id": "Q3", "family": "short_qa", "text": "Say hello.", "answers": ["hello", "hi", "hey"]},
    {"id": "Q4", "family": "short_qa", "text": "What is the largest planet in the solar system?", "answers": ["jupiter"]},
    {"id": "Q5", "family": "short_qa", "text": "How many legs does a spider have?", "answers": ["8", "eight"]},
    {"id": "Q6", "family": "short_qa", "text": "What year did World War II end?", "answers": ["1945"]},
    {"id": "Q7", "family": "short_qa", "text": "What is the boiling point of water in Celsius?", "answers": ["100", "one hundred"]},
    {"id": "Q8", "family": "short_qa", "text": "Who was the first president of the United States?", "answers": ["washington"]},
    {"id": "Q9", "family": "short_qa", "text": "What language is spoken in Brazil?", "answers": ["portuguese"]},
    {"id": "Q10", "family": "short_qa", "text": "What is 2 plus 2?", "answers": ["4", "four"]},
    # OPEN — P1/P2 are original gate prompts verbatim. Not correctness-scored.
    {"id": "P1", "family": "open", "text": "test", "answers": None},
    {"id": "P2", "family": "open", "text": "Write one sentence explaining what a hash table is.", "answers": None},
    {"id": "P3", "family": "open", "text": "Write a haiku about the moon.", "answers": None},
    {"id": "P4", "family": "open", "text": "Explain photosynthesis in two sentences.", "answers": None},
    {"id": "P5", "family": "open", "text": "Give a one-line shell command to list all files in the current directory.", "answers": None},
    {"id": "P6", "family": "open", "text": "Summarize the plot of Cinderella in one sentence.", "answers": None},
    {"id": "P7", "family": "open", "text": "Write a short limerick about coffee.", "answers": None},
    {"id": "P8", "family": "open", "text": "Explain recursion to a five-year-old in two sentences.", "answers": None},
    {"id": "P9", "family": "open", "text": "List the pros and cons of remote work, briefly.", "answers": None},
    {"id": "P10", "family": "open", "text": "Describe the taste of an orange in one sentence.", "answers": None},
]

# Disjoint GENERATE / SCORE partition (pre-registered). To use the battery as a
# SELECTOR — choosing calibration content to move a stratum — without the
# in-sample overfit that a detector-only battery invites, the content decision is
# made looking ONLY at the `generate` half; the reported verdict is read on the
# held-out `score` half. Rule: odd index within a family -> generate, even ->
# score. Balanced (5/5 per family) and boundary-stressers land on BOTH sides
# (generate: T1/T3/T5; score: T2/T10), so the held-out half keeps detection power.
# The full set (--split all, default) still runs everything for detector use.
for _p in PROMPTS:
    _p["split"] = "generate" if int(re.search(r"\d+", _p["id"]).group()) % 2 else "score"

# Content hash of the frozen prompt set (incl. the split partition) — stamped
# next to every score so a number is only compared against identical prompts.
PROMPTSET_SHA = hashlib.sha256(
    json.dumps(PROMPTS, sort_keys=True).encode()).hexdigest()[:16]


def serve_fingerprint(base_url):
    """Capture the served-model identity so a score records the stack it ran
    on (Rob: cross-session state on this hardware drifts; absolute counts do
    not survive a stack change, so the serve config is stamped, not assumed)."""
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/v1/models")
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.load(r)
        m = (data.get("data") or [{}])[0]
        return {"served_model": m.get("id"), "root": m.get("root"),
                "max_model_len": m.get("max_model_len")}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:80]}"}


def write_manifest(args, out_path):
    """One run-manifest JSON beside the JSONL: scorer + prompt-set provenance,
    the exact sampling config (temp/top_p/seed), and the serve fingerprint."""
    manifest = {
        "scorer_version": SCORER_VERSION,
        "promptset_sha": PROMPTSET_SHA,
        "arm": args.arm, "tag": args.tag, "model": args.model,
        "base_url": args.base_url,
        "sampling": {"temperature": TEMPERATURE, "top_p": args.top_p,
                     "seed": args.seed, "max_tokens": MAX_TOKENS},
        "reps": args.reps, "families": args.families, "split": args.split,
        "prompt_ids": args.prompt_ids or None,
        "serve": serve_fingerprint(args.base_url),
        "started": time.time(), "jsonl": out_path,
    }
    mpath = out_path.rsplit(".jsonl", 1)[0] + ".manifest.json"
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"manifest: {mpath}", flush=True)
    return mpath


def classify(n_tags, finish):
    if n_tags > 1:
        return "loop"
    if n_tags == 0:
        return "zero_tag_runaway" if finish != "stop" else "eos_in_think"
    return "clean" if finish == "stop" else "verbose"


def is_composite(category):
    return category in ("loop", "zero_tag_runaway")


def term_matches(term, region):
    return re.search(r"\b" + re.escape(term) + r"\b", region, re.IGNORECASE) is not None


def is_correct(answers, text):
    """Correctness on the answer region AFTER the first </think>. Caller must
    ensure the sample is clean (exactly one tag, finish=stop)."""
    region = text.split(CLOSE, 1)[1]
    for alt in answers:
        terms = [alt] if isinstance(alt, str) else alt
        if all(term_matches(t, region) for t in terms):
            return True
    return False


def post(base_url, body, timeout=1200):
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def run_arm(args):
    families = set(args.families.split(","))
    prompts = [p for p in PROMPTS if p["family"] in families]
    if args.split != "all":
        prompts = [p for p in prompts if p["split"] == args.split]
    if args.prompt_ids:
        wanted = set(args.prompt_ids.split(","))
        prompts = [p for p in prompts if p["id"] in wanted]
    out_path = f"{args.out_dir.rstrip('/')}/{args.arm}-{args.tag}.jsonl"
    write_manifest(args, out_path)
    out = open(out_path, "a")
    rows = []
    for p in prompts:
        for rep in range(args.reps):
            rec = {"arm": args.arm, "tag": args.tag, "prompt_id": p["id"],
                   "family": p["family"], "split": p["split"], "rep": rep,
                   "ts": time.time(),
                   "scorer_version": SCORER_VERSION, "seed": args.seed}
            body = {"model": args.model,
                    "prompt": f"{BOS}{USER}{p['text']}{ASSIST}<think>",
                    "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
                    "top_p": args.top_p, "skip_special_tokens": False}
            if args.seed is not None:
                body["seed"] = args.seed
            parsed = None
            for attempt in range(3):
                try:
                    d = post(args.base_url, body)
                    # parse inside the retry guard: a malformed 200 must not
                    # abort the arm (external review, item 8)
                    ch = d["choices"][0]
                    parsed = (ch.get("text") or "", ch.get("finish_reason"),
                              d["usage"]["completion_tokens"])
                    break
                except Exception as e:
                    err = f"{type(e).__name__}: {str(e)[:80]}"
                    print(f"  {p['id']:4s} rep{rep} attempt{attempt} {err}", flush=True)
                    time.sleep(10)
            if parsed is None:
                rec.update({"category": "error", "error": err})
                rows.append(rec); out.write(json.dumps(rec) + "\n"); out.flush()
                continue
            text, finish, comp_tokens = parsed
            n_tags = text.count(CLOSE)
            cat = classify(n_tags, finish)
            rec.update({"text": text, "finish_reason": finish,
                        "completion_tokens": comp_tokens,
                        "n_close_tags": n_tags, "category": cat,
                        "composite": is_composite(cat)})
            if cat == "clean" and p["answers"] is not None:
                rec["correct"] = is_correct(p["answers"], text)
            rows.append(rec); out.write(json.dumps(rec) + "\n"); out.flush()
            flag = cat if cat != "clean" else "ok"
            print(f"  {p['id']:4s} {p['text'][:34]:36s} {flag:16s} x{n_tags:<3d} "
                  f"{str(finish):6s} tok={comp_tokens:4d} "
                  f"{text.strip()[:40]!r}", flush=True)
    out.close()
    summarize(rows, args.arm)
    print(f"\nraw JSONL: {out_path}", flush=True)


def summarize(rows, arm):
    errors = sum(1 for r in rows if r["category"] == "error")
    rows = [r for r in rows if r["category"] != "error"]

    def agg(sub):
        n = len(sub)
        c = {k: sum(1 for r in sub if r["category"] == k) for k in
             ("loop", "zero_tag_runaway", "eos_in_think", "verbose", "clean")}
        comp = sum(1 for r in sub if r.get("composite"))
        stop = sum(1 for r in sub if r.get("finish_reason") == "stop")
        scored = [r for r in sub if "correct" in r]
        corr = sum(1 for r in scored if r["correct"])
        return n, c, comp, stop, corr, len(scored)

    print(f"\n=== {arm} — per-prompt strata (n, loop, ztr, eit, verb, clean, COMPOSITE, stop, correct/scored) ===")
    by_prompt = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], []).append(r)
    for p in PROMPTS:
        if p["id"] not in by_prompt:
            continue
        n, c, comp, stop, corr, ns = agg(by_prompt[p["id"]])
        print(f"  {p['id']:4s} {p['family']:9s} n={n:<3d} loop={c['loop']} "
              f"ztr={c['zero_tag_runaway']} eit={c['eos_in_think']} "
              f"verb={c['verbose']} clean={c['clean']} COMP={comp} "
              f"stop={stop} correct={corr}/{ns}")
    print(f"=== {arm} — per-family ===")
    fams = {}
    for r in rows:
        fams.setdefault(r["family"], []).append(r)
    for fam in ("terse", "short_qa", "open"):
        if fam not in fams:
            continue
        n, c, comp, stop, corr, ns = agg(fams[fam])
        print(f"  {fam:9s} n={n:<4d} COMPOSITE={comp}/{n} loop={c['loop']} "
              f"ztr={c['zero_tag_runaway']} eit={c['eos_in_think']} "
              f"verb={c['verbose']} stop={stop}/{n} correct={corr}/{ns}")
    n, c, comp, stop, corr, ns = agg(rows)
    print(f"  {'POOLED':9s} n={n:<4d} COMPOSITE={comp}/{n} loop={c['loop']} "
          f"ztr={c['zero_tag_runaway']} eit={c['eos_in_think']} "
          f"verb={c['verbose']} stop={stop}/{n} correct={corr}/{ns} errors={errors}")


def selftest(structship_path):
    failures = []

    def check(name, got, want):
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'} {name}: got {got!r} want {want!r}")
        if not ok:
            failures.append(name)

    # synthetic category cases
    check("loop", classify(3, "stop"), "loop")
    check("loop-at-cap", classify(14, "length"), "loop")
    check("zero-tag-runaway", classify(0, "length"), "zero_tag_runaway")
    check("eos-in-think", classify(0, "stop"), "eos_in_think")
    check("verbose", classify(1, "length"), "verbose")
    check("clean", classify(1, "stop"), "clean")
    check("composite-loop", is_composite("loop"), True)
    check("composite-ztr", is_composite("zero_tag_runaway"), True)
    check("composite-eit-excluded", is_composite("eos_in_think"), False)
    check("composite-verbose-excluded", is_composite("verbose"), False)
    # correctness: answer region + word boundary
    check("region-after-tag", is_correct(["408"], "we compute 408?</think>The answer is 408."), True)
    check("region-excludes-think", is_correct(["408"], "408 I think</think>four hundred eight"), False)
    check("boundary-7-not-17", is_correct(["7"], "x</think>17"), False)
    check("boundary-7-yes", is_correct(["7", "seven"], "x</think>There are 7."), True)
    check("boundary-au-not-because", is_correct(["au"], "x</think>because it is shiny"), False)
    check("boundary-au-yes", is_correct(["au"], "x</think>Au"), True)
    check("all-of-red-blue", is_correct([["red", "blue"]], "x</think>Red, yellow and blue."), True)
    check("all-of-missing-blue", is_correct([["red", "blue"]], "x</think>red and yellow"), False)
    check("case-insensitive", is_correct(["tokyo"], "x</think>TOKYO"), True)

    # positive control: reproduce §19 R4's decomposition of the shipped arm
    # from the archived gate output (structship.out).
    if structship_path:
        pat = re.compile(r"x(\d+)\s+(stop|length)\s+tok=")
        cats = {}
        for line in open(structship_path):
            m = pat.search(line)
            if not m:
                continue
            cat = classify(int(m.group(1)), m.group(2))
            cats[cat] = cats.get(cat, 0) + 1
        check("structship n", sum(cats.values()), 36)
        check("structship loops", cats.get("loop", 0), 12)
        check("structship zero-tag-runaways", cats.get("zero_tag_runaway", 0), 5)
        check("structship verbose", cats.get("verbose", 0), 2)
        check("structship eos-in-think", cats.get("eos_in_think", 0), 0)
        check("structship clean", cats.get("clean", 0), 17)
        check("structship composite 17/36",
              cats.get("loop", 0) + cats.get("zero_tag_runaway", 0), 17)

    # battery composition asserts (pre-registered design)
    check("30 prompts", len(PROMPTS), 30)
    check("terse family n=10", sum(1 for p in PROMPTS if p["family"] == "terse"), 10)
    originals = ["What is the capital of France?",
                 "What is 17 times 24? Reply with only the number.", "test",
                 "Name three primary colors.",
                 "Write one sentence explaining what a hash table is.",
                 "Say hello."]
    texts = {p["text"] for p in PROMPTS}
    check("6 original prompts verbatim", all(o in texts for o in originals), True)

    # provenance: a score must carry a scorer version and a stable prompt hash
    check("scorer_version is set", isinstance(SCORER_VERSION, str) and bool(SCORER_VERSION), True)
    recomputed = hashlib.sha256(json.dumps(PROMPTS, sort_keys=True).encode()).hexdigest()[:16]
    check("promptset_sha stable", PROMPTSET_SHA == recomputed, True)
    check("promptset_sha length", len(PROMPTSET_SHA), 16)

    # disjoint generate/score split (pre-registered; detector -> selector held-out)
    gen = {p["id"] for p in PROMPTS if p["split"] == "generate"}
    sco = {p["id"] for p in PROMPTS if p["split"] == "score"}
    check("split covers all 30", len(gen) + len(sco), 30)
    check("split disjoint", gen & sco, set())
    check("generate half = 15", len(gen), 15)
    check("score half = 15", len(sco), 15)
    for fam in ("terse", "short_qa", "open"):
        g = sum(1 for p in PROMPTS if p["family"] == fam and p["split"] == "generate")
        s = sum(1 for p in PROMPTS if p["family"] == fam and p["split"] == "score")
        check(f"{fam} split 5/5", (g, s), (5, 5))
    # boundary-stressers (the informative numeric sub-stratum) on BOTH sides
    check("stressers in generate", {"T1", "T3", "T5"} <= gen, True)
    check("stressers in score", {"T2", "T10"} <= sco, True)

    print(f"\nselftest: {'ALL PASS' if not failures else 'FAILURES: ' + ', '.join(failures)}")
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("arm", nargs="?")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--families", default="terse,short_qa,open")
    ap.add_argument("--prompt-ids", default="",
                    help="comma-separated prompt ids to restrict to")
    ap.add_argument("--top-p", type=float, default=TOP_P,
                    help="sampling top_p (0.95 = battery default; 1.0 only "
                         "for the declared topp1 sensitivity run)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--split", choices=["generate", "score", "all"], default="all",
                    help="disjoint prompt partition: 'generate' (pick calibration "
                         "content on this half), 'score' (held-out verdict), or "
                         "'all' (default, detector use)")
    ap.add_argument("--seed", type=int, default=None,
                    help="sampling seed, stamped into the manifest and every "
                         "row for reproducibility (default: unset)")
    ap.add_argument("--selftest", nargs="?", const="", metavar="STRUCTSHIP_OUT")
    args = ap.parse_args()
    if args.selftest is not None:
        sys.exit(selftest(args.selftest or None))
    if not args.model or not args.arm:
        ap.error("model and arm are required unless --selftest")
    run_arm(args)


if __name__ == "__main__":
    main()
