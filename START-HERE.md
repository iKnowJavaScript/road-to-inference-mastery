# Start here

**You only need this one file.** Rewritten each stage. Everything else opens when this says so.

---

## Running alongside, 7 Dec – 30 Jan: AI Safety Context Accelerator

**`ai-safety/context-accelerator-plan.md`** has the 8-week plan. The course comes first; Lab 05 runs in
course week 1, and Lab 06 (a trusted monitor) is the bridge between the two tracks.

---

## Ch 5 read · Lab 05 is one scripted GPU session

| Open it | When | What |
|---|---|---|
| **`notes/ch05-techniques.md`** | now | The five techniques, plus why your Lab 04 prefix-cache read 0.0% and what your cost miss really was |
| **`labs/lab-05-techniques/README.md`** | before launching | Runbook. The pre-flight is $0 and saves GPU-minutes |
| `labs/lab-05-techniques/prediction.md` | before launching | Predict each technique's delta before you measure it |

### 1 · Read the note — *40 min*

Three things in it you can act on immediately:

- **Your 0.0% prefix cache hit rate has three candidate causes**, in likelihood order, each ruled out
  by one `curl`. Chapter 5.3.1 also gives the rule that makes or breaks the technique: caching runs
  from the start of the sequence to the **first differing token**, so novel tokens go **last**.
- **Speculation needs the idle compute you measured.** You were memory-bound to batch 64 with compute
  sitting spare — that's exactly what speculation converts into tokens. And it's why it must be
  disabled at high batch: the two techniques fight.
- **Your cost miss decomposes.** Predicted $0.174/M, measured $0.323/M. Swap in the price you
  actually paid and the prediction becomes $0.264 — so **60% of the miss was stale pricing, not a bad
  performance model.** Your throughput estimate was within 22%. I've updated `prices.json` to
  distinguish *observed* from *listed* rates, because the $2.90 you predicted against wasn't payable
  from Lagos.

Sections 5.4 and 5.5 — parallelism and disaggregation — are **read, don't run**. You're three orders
of magnitude below the traffic that justifies disaggregation, and knowing that is the senior answer.
The note gives you the interview-ready version: TP for latency in a node, EP for throughput and
across nodes, PP only when forced, and the reason is always the interconnect.

### 2 · Lab 05 — *one session, ~$7–11*

```bash
RATE_USD_HR=4.40 ./run-ab.sh
```

Launches vLLM per config, waits for `/health`, runs 400 requests at concurrency 32, saves the JSON,
scrapes the server counters, tears down, next. ~8–12 min each, seven configs, then a comparison
table. **Watch the first one come up, then walk away.**

It folds in both Chapter 4 debts: the `prefix_cache` config settles the 0.0% mystery, and `kv_wall`
finally hits the wall — `--max-num-seqs 256` plus a 3,161-token prompt, since your Lab 04 requests
were ~250 tokens, which is why peak KV read 4.1%.

**Do the $0 pre-flight first.** Dry-run `vllm serve --help | grep -E 'speculative|prefix-caching'`
and fix any flag that drifted in your version — `--speculative-config` especially. A failed launch
still bills you.

**The quality check is not optional.** FP8 is the only lossy technique in the chapter; a speed number
without a quality number isn't a result. `quality-check.mjs` is eight prompts at temperature 0 and a
`diff`.

### 3 · Write it up

**"Every vLLM optimization, measured on one GPU."** The most portfolio-valuable thing in the plan:
real deltas, a quality check, hardware you paid for, predictions committed first. Lead with the
table and **include the row that didn't help** — n-gram on prose — because that's what proves you
measured rather than copied.

---

## One housekeeping thing, your call

The repo is public and you deliberately took your name out of the README. But every commit is
authored `Victor Omolayo <hibgliandco@gmail.com>`, and one older commit uses a different personal
address. Git author fields are visible on every commit page on GitHub.

If the README removal was a privacy decision, the author field undoes it. Options: set a
GitHub-provided noreply address for future commits, or rewrite history with `git filter-repo` (safe
here — you're the only contributor). If you already knew and don't mind, ignore this.

---

## Still open

- [x] Fill in `labs/lab-05-techniques/prediction.md` and commit it
- [ ] The `TODO` in `bench.mjs` — percentage-under-target TTFT
- [ ] The network tax: bench from the pod vs from Lagos (one extra run, nearly free)
- [x] `.DS_Store` is untracked and not ignored — one line in `.gitignore`

---

## Where you are

- [x] **Ch 0–1** · Lab 01 — skew, per-metric sample size, the 5.1× cost dial, the reasoning-token bug
- [x] **Ch 2–3** · Labs 02–03 — roofline, batch-296, FlashAttention's 33×, $/M tokens, the KV wall
- [x] **Ch 4** · Lab 04 — first GPU session. 149 tok/s at batch 1 (73% of ceiling), 40× throughput
      for −18% per-user latency, 91% of TTFT was queue at 128 users, $13.80 spent
- [x] **Ch 5** · Lab 05 — FP8 +42%, n-gram speculation +65% on code / −11% on prose, prefix cache 0
      hits (64-token blocks), chunks ≠ tokens bench fix, TTFT is noise at this scale, $3.19 spent
- [ ] **Ch 6–7** · Labs 06–07 ← next
- [ ] Capstone — AWS EKS + Terraform, per your hiring plan

No dates. The order is what matters.
