# boundary-battery

A small, dependency-free behavioral battery for **thinking-boundary defects in
served quantized reasoning models** — the failure class that KL/PPL and
greedy-smoke gates are structurally blind to.

Quantized reasoning models (DeepSeek-V4-Flash, Qwen3-thinking, etc.) can stutter
or fail to emit a clean `</think>` under **sampling** on specific prompt shapes,
while the answer itself stays correct. Argmax gates (greedy-smoke) take the path
where the boundary token still wins; distributional gates (KL/PPL) average a
per-token near-tie at one boundary position into noise. Under a token cap the
model then never reaches its answer — it presents as a hang. This battery
samples the boundary directly and scores it mechanically.

It talks to any **OpenAI-compatible** `/v1` endpoint (vLLM, etc.). Standard
library only — no torch, no deps.

## What's here

- **`battery.py`** — the reusable instrument. Generates sampled completions over
  a fixed prompt set (terse / short_qa / open families, with a numeric
  boundary-stressing sub-stratum), and applies a **frozen scorer** that
  classifies each generation as `loop` (>1 `</think>`), `zero_tag_runaway`
  (0 `</think>` and `finish != stop`), `eos_in_think`, `verbose`, or `clean`.
  The primary endpoint is the composite `loop OR zero_tag_runaway`. Correctness
  is scored only on clean generations, on the answer region after the first
  `</think>`, by word-boundary match. Writes one JSONL row per generation.
  Read conditions are inlined in the module docstring (they were pre-registered
  before any data existed).

- **`analyze_battery.py`** — a **study-specific decision harness**, included as a
  worked template. It applies a pre-registered arm-vs-control decision rule
  (Fisher exact one-sided, guard strata) that was written for one specific
  ship question. The *scorer* and *battery* in `battery.py` are general; this
  file's thresholds and the arm names it references are ours — adapt them, or
  just reuse the `stratum` / `fisher_one_sided` helpers.

## Usage

```bash
# 1. generate — point at a served model, tag the arm. --seed is stamped for
#    reproducibility; a run-manifest (scorer version, prompt-set hash, sampling
#    config, serve fingerprint) is written next to the JSONL automatically.
python3 battery.py <served-model-name> myarm \
    --base-url http://localhost:8000 --reps 6 --seed 0 --out-dir .

# high-rep numeric sub-stratum (the boundary-stressing prompts)
python3 battery.py <served-model-name> myarm-ext \
    --prompt-ids T1,T2,T3,T5,T10 --reps 24 --tag stackext

# 2. read — arm vs a control JSONL (template; adapt the decision to your study).
#    --json-out writes a CONTROL-RELATIVE machine-readable summary (per-stratum
#    arm/control/delta) with a comparability flag from the two manifests.
python3 analyze_battery.py --control control-main.jsonl --v2ayot myarm-main.jsonl \
    --json-out myarm-vs-control.json

# self-tests (no server needed)
python3 battery.py --selftest
python3 analyze_battery.py --selftest
```

## Provenance & comparability

A battery number is only meaningful next to another number produced under the
**same scorer, the same prompts, and the same stack**. So each generate run
stamps `scorer_version` and a `promptset_sha` into every row and into a sidecar
`<arm>-<tag>.manifest.json` that also records the sampling config (temperature,
top_p, seed) and a serve fingerprint (served model id, root, `max_model_len`).
Reporting is **control-relative**: `analyze_battery.py --json-out` expresses each
stratum as arm, BF16 control, and their delta — never an absolute count alone —
and sets `comparable: false` if the arm and control manifests disagree on scorer
version or prompt hash, so cross-scorer or cross-stack numbers are never silently
compared. Bump `SCORER_VERSION` only when the scorer semantics change; the prompt
hash updates automatically if a prompt is edited.

## Detector vs. selector — the disjoint generate/score split

Used as a **detector**, the battery just flags a boundary defect, and the full
prompt set is fine (`--split all`, the default). But if you use it to **select** —
to *choose* calibration content that moves a stratum — scoring on the same prompts
you tuned against is in-sample, and the number overstates the gain. (This is the
exact trap a DSV4-Flash re-quant fell into: numeric-triplet calibration moved the
numeric stratum, and a paired tool-eval bench later showed the "win" cost hard
tool-use.)

So the prompt set carries a **pre-registered, disjoint partition**: odd index
within a family → `generate`, even → `score`. Balanced 5/5 per family, with
boundary-stressers on both sides (`generate`: T1/T3/T5; `score`: T2/T10) so the
held-out half keeps detection power. Choose calibration content looking only at
the generate half; report the verdict on the held-out score half:

```bash
# development — pick calibration content against this half only
python3 battery.py <model> myarm --split generate --seed 0
# held-out verdict — never looked at during development
python3 battery.py <model> myarm-score --split score --seed 0
python3 analyze_battery.py --control ctrl-score.jsonl --v2ayot myarm-score.jsonl \
    --split score --json-out verdict.json
```

Every row and manifest stamps its `split`; `--json-out` records it too. The
partition is part of the prompt set, so editing it moves `promptset_sha` and a
number can't be silently compared across a different split. Selecting on the
battery still wants a **second axis with veto power** (a tool bench) alongside the
held-out score — the score half controls in-sample overfit, the veto axis catches
capability the battery can't see.

## Why it exists

Built during a DeepSeek-V4-Flash-0731 quantization study. Three independently
built quants of that model had WikiText-2 PPL within ~3% of each other — all
would pass a PPL gate — yet their composite battery scores spanned a 6× range
(14/180 → 83/180). PPL could not distinguish the clean artifact from the broken
one; the battery could, and localized the defect to specific numeric prompts,
which let a calibration-content change eliminate it (7/48 → 0/48 on the boundary
sub-stratum). The takeaway that generalizes: a quantization ship gate wants a
**behavioral component alongside** its KL/PPL, because the boundary-token
distribution under sampling is an axis those gates can't see.

## License

Apache-2.0.
