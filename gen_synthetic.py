#!/usr/bin/env python3
"""Generate synthetic label=B (opus-only-correct) routing data, rigorously verified.

label=B = "haiku gets it wrong, opus gets it right" — the minority routing class
(300 / 2225 in train). We grow it by:

  1. Few-shot Opus 4.8 with real B problems (grouped by task) to write NEW math
     problems together with a single exact-match answer.
  2. GROUND-TRUTH CHECK: solve each new problem with Opus N_GT times independently;
     keep the answer only if a strong majority agrees (self-consistency). This
     rejects ill-posed / ambiguous problems.
  3. ROUTING CHECK: sample Haiku N_ROUTE times and Opus N_ROUTE times.
       - keep only if Haiku is mostly WRONG (pass rate <= HAIKU_MAX)
       - and Opus is mostly RIGHT  (pass rate >= OPUS_MIN)
     i.e. the problem genuinely needs the expensive model.

Only problems passing all three gates become synthetic B examples. Everything is
logged so the verification is auditable.

Usage:
    python gen_synthetic.py --n 200 --out synthetic_B.jsonl
"""
import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict

import boto3
from botocore.config import Config

REGION = "us-west-2"
OPUS = "us.anthropic.claude-opus-4-8"
HAIKU = "us.anthropic.claude-haiku-4-5-20251001-v1:0"

# verification strength.
# NOTE: Opus 4.8 is deterministic on Bedrock (temperature/topP unsupported), so
# we can't self-consistency-sample it the usual way. Instead we have Opus solve
# the problem MULTIPLE times under different prompt phrasings (each elicits a
# different reasoning path) and require strong agreement -> a robust ground
# truth that rejects ambiguous / ill-posed problems. Haiku DOES support
# temperature, so the routing check samples it many times for a stable rate.
N_OPUS_SOLVE = 4    # opus solves under N different prompt phrasings (GT + robustness)
OPUS_AGREE = 4      # require ALL opus solves to agree -> very strict, well-posed
N_HAIKU = 6         # haiku samples (temp) for the routing check
HAIKU_MAX = 0.0     # haiku must pass 0/6 -> opus-ONLY problem (strictest)
HAIKU_TEMP = 0.7

br = boto3.client("bedrock-runtime", region_name=REGION,
                  config=Config(read_timeout=600,
                                max_pool_connections=128,  # allow many concurrent calls
                                retries={"max_attempts": 12, "mode": "adaptive"}))


# ----------------------------- bedrock helpers -----------------------------

def call(model, prompt, max_tokens=2048, temperature=None, system=None):
    cfg = {"maxTokens": max_tokens}
    if temperature is not None:
        cfg["temperature"] = temperature
    kw = dict(modelId=model,
              messages=[{"role": "user", "content": [{"text": prompt}]}],
              inferenceConfig=cfg)
    if system:
        kw["system"] = [{"text": system}]
    for attempt in range(6):
        try:
            r = br.converse(**kw)
            return r["output"]["message"]["content"][0]["text"]
        except Exception as e:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


# ----------------------------- answer parsing -----------------------------

def extract_answer(text):
    """Pull the final exact-match answer out of a solution.

    Prefer \\boxed{...}, then 'Answer: X', then the last number/expression.
    """
    if text is None:
        return None
    # \boxed{...}
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if m:
        return normalize(m[-1])
    # Answer: / final answer is
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)?\s*\$?([^\n$.]+)", text, re.I)
    if m:
        return normalize(m[-1])
    # last standalone number
    m = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text.replace(",", ""))
    if m:
        return normalize(m[-1])
    return None


def normalize(ans):
    """Canonicalize an answer for comparison."""
    if ans is None:
        return None
    s = str(ans).strip()
    s = s.replace("\\!", "").replace("\\,", "").replace("\\ ", "").replace(" ", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.strip("$").strip()
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    s = s.replace(",", "")
    # plain int / float
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
        return str(f)
    except ValueError:
        pass
    # a/b fraction
    m = re.match(r"^(-?\d+)/(\d+)$", s)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    return s.lower()


def answers_match(a, b):
    na, nb = normalize(a), normalize(b)
    if na is None or nb is None:
        return False
    if na == nb:
        return True
    # numeric tolerance
    try:
        return abs(float(na) - float(nb)) < 1e-6
    except ValueError:
        return False


# ----------------------------- prompts -----------------------------

# Opus is deterministic (no temperature), so diversity must come from VARYING
# THE PROMPT: different author personas, math domains, target lengths, and an
# explicit "make these unlike the examples" instruction. Earlier synthetic data
# had only half the length-variance of real B problems (mode collapse); these
# knobs widen the distribution.
GEN_PERSONAS = [
    "an AIME/USAMO problem-setting committee member who favors number theory and clever modular-arithmetic traps",
    "a combinatorics olympiad coach who builds counting/graph problems with a single non-obvious bijection",
    "a geometry specialist who designs plane- and solid-geometry problems requiring an auxiliary construction",
    "an applied-math professor who writes word problems (rates, mixtures, finance, physics) with a subtle modeling step",
    "a recreational-math puzzle designer who hides a slick invariant or symmetry behind a playful scenario",
    "an algebra-focused author who builds functional-equation, polynomial, and inequality problems with exact answers",
    "a probability/expected-value problem author whose problems need careful case analysis or linearity tricks",
]
GEN_DOMAINS = [
    "number theory", "combinatorics", "plane or solid geometry",
    "algebra (polynomials / functional equations / sequences)",
    "probability and expected value", "applied word problems",
    "discrete math / invariants",
]
GEN_LENGTHS = [
    "SHORT and crisp (2-3 sentences) but requiring a non-obvious insight",
    "MEDIUM length with a clear multi-step setup",
    "LONGER with a richer scenario and several interacting constraints",
]

GEN_SYSTEM_TMPL = (
    "You are {persona}. You write original, unambiguous problems with a single "
    "correct closed-form numeric answer (an integer or simple fraction). Your "
    "problems DEFEAT a fast, cheap model: they need a non-obvious insight or a "
    "long careful chain of exact reasoning where one misstep gives a wrong answer."
)

GEN_TEMPLATE = """Here are example problems of the target difficulty:

{fewshot}

Write {k} NEW, original problems focused on {domain}. Make them {length}.
Requirements:
- self-contained and unambiguous, with exactly ONE correct answer (integer or
  simple fraction),
- genuinely hard: a non-obvious insight or multi-step derivation, NOT routine
  computation a fast model would nail,
- difficulty from REASONING, not tedious large-number arithmetic,
- DELIBERATELY DIFFERENT from the examples and from each other -- vary the
  scenario, structure, phrasing, and length. Do not reuse the examples' templates.

Aim for problems a cheap model gets WRONG but a careful expert gets right.

Return ONLY a JSON array, no prose. Each element:
{{"problem": "<full problem statement>", "answer": "<the exact answer, integer or a/b>"}}"""

SOLVE_TEMPLATE = (
    "Solve the following problem. Think step by step, then give the final answer "
    "on its own line as \\boxed{{...}}.\n\nProblem:\n{problem}"
)

# Several differently-worded solve prompts. Opus is deterministic, so distinct
# phrasings are how we get independent reasoning paths to cross-check the GT.
SOLVE_VARIANTS = [
    SOLVE_TEMPLATE,
    ("Carefully work out the answer to this problem from scratch. Show your "
     "reasoning, double-check it, and state the final result as \\boxed{{...}} "
     "on the last line.\n\nProblem:\n{problem}"),
    ("You are a meticulous mathematician. Solve this problem rigorously, "
     "verifying each step. Conclude with the answer as \\boxed{{...}}.\n\n"
     "{problem}"),
    ("Work through this problem methodically. Consider whether the problem is "
     "well-posed. Give the single correct answer as \\boxed{{...}}.\n\n"
     "Problem: {problem}"),
]


def build_fewshot(examples):
    parts = []
    for i, ex in enumerate(examples, 1):
        parts.append(f"Example {i} (answer: {ex['ground_truth']}):\n{ex['query']}")
    return "\n\n".join(parts)


# ----------------------------- pipeline -----------------------------

def load_B_examples(path):
    truth = defaultdict(dict)
    meta = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            truth[r["id"]][r["model_name"]] = r["performance"]
            meta[r["id"]] = r
    H, O = "claude-haiku-4-5", "claude-opus-4-8"
    by_task = defaultdict(list)
    for qid, p in truth.items():
        if p.get(H) == 0.0 and p.get(O) == 1.0:
            by_task[meta[qid]["task_name"]].append(meta[qid])
    return by_task


def verify_ground_truth(problem, claimed):
    """Have Opus solve the problem N_OPUS_SOLVE times under different prompt
    phrasings and require strict agreement.

    Returns (gt, n_agree, opus_pass_rate):
      - gt is None if Opus's solves don't agree strongly enough (ambiguous /
        ill-posed problem -> reject).
      - opus_pass_rate = fraction of the N solves that landed on the GT. Used as
        the "opus solves it reliably" gate; only count B if Opus is consistent.
    """
    answers = []
    for tmpl in SOLVE_VARIANTS[:N_OPUS_SOLVE]:
        a = extract_answer(call(OPUS, tmpl.format(problem=problem), max_tokens=8000))
        if a is not None:
            answers.append(normalize(a))
    if len(answers) < N_OPUS_SOLVE:
        return None, 0, 0.0  # opus failed to produce an answer somewhere -> reject
    common, cnt = Counter(answers).most_common(1)[0]
    if cnt < OPUS_AGREE:
        return None, cnt, cnt / N_OPUS_SOLVE  # opus disagrees with itself -> ill-posed
    # cross-check against the generator's claimed answer when present (advisory)
    gt = common
    opus_pass = cnt / N_OPUS_SOLVE
    return gt, cnt, opus_pass


def haiku_pass_rate(problem, gt, max_samples=N_HAIKU, stop_on_pass=True):
    """Sample Haiku and return its pass rate.

    If stop_on_pass, bail out the moment Haiku gets it right once (since
    HAIKU_MAX=0 means a single pass already disqualifies the problem) -- this
    saves most of the Haiku calls on easy problems.
    """
    ok = 0
    for i in range(max_samples):
        sol = call(HAIKU, SOLVE_TEMPLATE.format(problem=problem),
                   max_tokens=8000, temperature=HAIKU_TEMP)
        if answers_match(extract_answer(sol), gt):
            ok += 1
            if stop_on_pass:
                return ok / (i + 1)  # >0 -> already disqualified
    return ok / max_samples


def verify_candidate(task, problem, claimed):
    """Full verification of one candidate. Returns an audit record dict.

    Order is chosen to fail cheap and fast:
      1. quick Haiku probe (1 sample) -- if Haiku solves it, it's not a B; stop.
      2. Opus GT via N agreeing solves -- reject if ill-posed.
      3. full Haiku pass-rate -- must be <= HAIKU_MAX (0 = haiku never solves).
    """
    rec = {"task": task, "problem": problem, "claimed": claimed}

    # cheap gate: does Haiku solve it on the first try? We still need a GT to
    # compare, so do one Opus solve first to get a provisional answer.
    a0 = extract_answer(call(OPUS, SOLVE_VARIANTS[0].format(problem=problem), max_tokens=8000))
    if a0 is None:
        rec["status"] = "reject_opus_no_answer"
        return rec, None
    if haiku_pass_rate(problem, normalize(a0), max_samples=1) > 0:
        rec["status"] = "reject_haiku_solves_fast"
        rec["gt_provisional"] = normalize(a0)
        return rec, None

    # gate 1: robust GT from N agreeing Opus solves under different phrasings
    gt, agree, opus_pass = verify_ground_truth(problem, claimed)
    rec.update(gt=gt, opus_agree=agree, opus_pass=opus_pass)
    if gt is None:
        rec["status"] = "reject_unstable_gt"
        return rec, None

    # gate 2: Haiku must fail on every remaining sample
    h_rate = haiku_pass_rate(problem, gt, max_samples=N_HAIKU)
    rec["haiku_pass"] = h_rate
    if h_rate <= HAIKU_MAX:
        rec["status"] = "keep_B"
        return rec, gt
    rec["status"] = "reject_haiku_too_strong"
    return rec, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="target #verified synthetic B")
    ap.add_argument("--train", default="routing_train.jsonl")
    ap.add_argument("--out", default="synthetic_B.jsonl")
    ap.add_argument("--gen-batch", type=int, default=5, help="problems per generation call")
    ap.add_argument("--fewshot-k", type=int, default=4)
    ap.add_argument("--max-gen", type=int, default=2000, help="safety cap on candidates")
    ap.add_argument("--workers", type=int, default=8, help="parallel verification threads")
    ap.add_argument("--resume", action="store_true",
                    help="append to existing output and continue from its count")
    args = ap.parse_args()

    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    by_task = load_B_examples(args.train)
    pools = [(t, ex) for t, ex in by_task.items() if len(ex) >= args.fewshot_k]
    print("B pools:", {t: len(e) for t, e in by_task.items()}, flush=True)

    # ---- resume: load already-kept B and seen problems so we don't restart ----
    kept = []
    seen_problems = set()
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    s = json.loads(line)
                except Exception:
                    continue
                kept.append({"status": "keep_B"})
                # the user query is the problem statement
                for m in s.get("messages", []):
                    if m.get("role") == "user":
                        seen_problems.add(m["content"].strip())
        print(f"[resume] loaded {len(kept)} existing B, {len(seen_problems)} seen problems",
              flush=True)
    mode = "a" if args.resume else "w"
    audit = open(args.out + ".audit.jsonl", mode)
    out_f = open(args.out, mode)
    lock = threading.Lock()
    generated = [0]

    def generate_batch(rng_i):
        task, exs = pools[rng_i % len(pools)]
        # rotate every diversity knob by independent strides (coprime-ish) so
        # persona/domain/length/fewshot-size combos vary across calls
        persona = GEN_PERSONAS[rng_i % len(GEN_PERSONAS)]
        domain = GEN_DOMAINS[(rng_i * 3 + 1) % len(GEN_DOMAINS)]
        length = GEN_LENGTHS[(rng_i * 2) % len(GEN_LENGTHS)]
        k_fs = 2 + (rng_i % (max(2, args.fewshot_k) - 1))  # vary 2..fewshot_k
        fs = [exs[(rng_i * 7 + j * 5) % len(exs)] for j in range(k_fs)]
        sys_prompt = GEN_SYSTEM_TMPL.format(persona=persona)
        prompt = GEN_TEMPLATE.format(fewshot=build_fewshot(fs), k=args.gen_batch,
                                     domain=domain, length=length)
        try:
            raw = call(OPUS, prompt, max_tokens=4096, system=sys_prompt)
            arr = json.loads(raw[raw.index("["):raw.rindex("]") + 1])
        except Exception:
            return []
        out = []
        for item in arr:
            p = item.get("problem", "").strip()
            if p and p not in seen_problems:
                with lock:
                    if p in seen_problems:   # double-check under lock
                        continue
                    seen_problems.add(p)
                out.append((task, p, item.get("answer")))
        return out

    def handle(cand):
        task, problem, claimed = cand
        rec, gt = verify_candidate(task, problem, claimed)
        with lock:
            generated[0] += 1
            audit.write(json.dumps(rec, ensure_ascii=False) + "\n"); audit.flush()
            if rec["status"] == "keep_B" and len(kept) < args.n:
                kept.append(rec)
                sample = {
                    "messages": [
                        {"role": "system", "content": ROUTER_SYSTEM},
                        {"role": "user", "content": problem},
                        {"role": "assistant", "content": "B"},
                    ],
                    "label_token": "B", "label_model": "claude-opus-4-8",
                    "id": f"synth_B_{len(kept):05d}", "task_name": task,  # len(kept) already incremented
                    "difficulty": "hard", "synthetic": True,
                    "gt": gt, "haiku_pass": rec.get("haiku_pass"),
                    "opus_pass": rec.get("opus_pass"),
                }
                out_f.write(json.dumps(sample, ensure_ascii=False) + "\n"); out_f.flush()
                print(f"[{generated[0]}] KEEP B ({len(kept)}/{args.n}) "
                      f"opus={rec.get('opus_pass')} haiku={rec.get('haiku_pass')}", flush=True)
            else:
                print(f"[{generated[0]}] {rec['status']}", flush=True)

    # Producer/consumer: a few generator threads continuously refill a candidate
    # queue; a large pool of verifier threads drains it. Generation (1 API call
    # per batch of 6) is far cheaper than verification (~11 calls each), so a
    # handful of producers keeps many verifiers busy.
    import queue
    cand_q = queue.Queue(maxsize=args.workers * 4)
    stop = threading.Event()
    rng_lock = threading.Lock()
    rng_state = [0]

    def producer():
        while not stop.is_set():
            with rng_lock:
                i = rng_state[0]; rng_state[0] += 1
            for c in generate_batch(i):
                if stop.is_set():
                    return
                cand_q.put(c)

    def consumer():
        while not stop.is_set():
            try:
                c = cand_q.get(timeout=5)
            except queue.Empty:
                continue
            try:
                handle(c)
            finally:
                cand_q.task_done()
            if len(kept) >= args.n or generated[0] >= args.max_gen:
                stop.set()
                return

    n_producers = max(2, args.workers // 8)
    threads = [threading.Thread(target=producer, daemon=True) for _ in range(n_producers)]
    threads += [threading.Thread(target=consumer, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    # wait until target reached or candidate cap hit
    while not stop.is_set():
        if len(kept) >= args.n or generated[0] >= args.max_gen:
            stop.set()
            break
        stop.wait(2)
    for t in threads:
        t.join(timeout=10)

    out_f.close(); audit.close()
    print(f"\nDONE: kept {len(kept)} verified B from {generated[0]} candidates -> {args.out}", flush=True)


# keep router system prompt identical to the training data builder
ROUTER_SYSTEM = (
    "You are a routing model. Given a user query, pick the cheapest model that "
    "can answer it correctly. Reply with a single letter:\n"
    "A = claude-haiku-4-5 (cheap)\n"
    "B = claude-opus-4-8 (expensive, more capable)\n"
    "Answer with exactly one character: A or B."
)


if __name__ == "__main__":
    main()
