# Roadmap

Pace: 2 chapters per stage, as fast as the labs allow. The book is ~46,000 words across 8 chapters, so the reading is
light (2–4 hours/week). **The labs are the real work** — budget 6–10 hours/week for those.

**No dates.** The original timeline was pegged to an AWS event that has passed. What survives is
the order — and the rule that no stage ends without a measurement you made yourself.

---

## Stage 1 · Ch 0 (Inference) + Ch 1 (Prerequisites)

The framing chapters. Ch 0 is the map of the whole field; Ch 1 is the product/economics thinking
that has to happen *before* any optimization is meaningful.

**Lab 01 — Latency Truth.** Build the measuring instrument you'll use for the rest of the book:
a harness that measures TTFT, inter-token latency, perceived TPS, total TPS, and full percentile
distributions against any OpenAI-compatible endpoint. No GPU needed.

**Why this lab first:** Ch 1.4 defines the metrics, but reading "P99 matters more than mean" and
*watching your own P99 sit 4x above your mean* are different educations. Everything in weeks 2–5
is judged with this tool.

**Deliverable:** `benchmarks/w1-baseline-*.json` + a latency profile of at least two providers.
**Post:** "TPS is not one number" — the perceived-vs-total TPS distinction, with your own data.

---

## Stage 2 · Ch 2 (Models) + Ch 3 (Hardware)

The densest theory in the book, and the part with no shortcut. Ch 2 builds from linear layers to
attention to the ops:byte ratio; Ch 3 reads a GPU spec sheet properly.

**Lab 02 — Roofline.** Implement the arithmetic-intensity calculation from Ch 2.4 as a script:
given a model config (params, layers, hidden dim, heads, KV heads) and a GPU (FLOPS, memory
bandwidth), print whether prefill and decode are compute-bound or memory-bound, and the
theoretical ceiling for each.

**Lab 03 — Spec Sheet Teardown.** Table of H100 / L40S / A100 / B200 by FLOPS at each precision,
HBM capacity, bandwidth, NVLink, and **$/hour on each provider you can actually buy from**.
Then: for a 7B model at bf16, which SKU gives the best tokens/dollar? Predict, then verify in W3.

**Deliverable:** `labs/lab-02-roofline/roofline.py` that correctly predicts a real measurement.
**Post:** "Why your LLM is memory-bound and what that means for your bill."

> This is the week where a systems engineer's instincts pay off: ops:byte is just the classic
> compute-vs-IO bound question you already reason about for databases, applied to a GPU.

---

## Stage 3 · Ch 4 (Software) + Ch 5 (Techniques)

**First GPU spend week.** Rent by the hour, do the work, destroy the instance.

**Lab 04 — vLLM in anger.** Deploy an open model (Qwen3-8B or Llama-3.1-8B) on a rented H100.
Serve it, hit it with the Lab 01 harness, then re-run with the standard benchmark tooling
(`vllm bench serve`, `genai-perf`) and reconcile the numbers with your Lab 02 prediction.

**Lab 05 — Technique A/B.** Same model, same hardware, measure the delta from each of:
FP8 quantization · prefix caching on/off · speculative decoding (n-gram, then a draft model) ·
tensor parallelism at TP=1 vs TP=2. One variable at a time, quality checked each time.

**Deliverable:** A results table with real deltas, not vendor claims. This is the single most
portfolio-valuable artifact in the whole plan.
**Post:** "I measured every vLLM optimization on one model. Here's what actually moved."

**Budget:** ~10–14 H100-hours. See "GPU spend plan" below.

---

## Stage 4 · Ch 6 (Modalities) + Ch 7 (Production)

**Lab 06 — Beyond tokens.** Pick one non-LLM modality and learn its metrics properly. Recommended:
streaming ASR with Whisper (Ch 6.3) — it has genuinely different latency mechanics (single-chunk
vs long-file optimization) and it's the modality with the most real product demand right now.

**Lab 07 — Production shape.** The chapter that is 80% familiar to you and 20% new. Containerize
the Ch 4 deployment, put it behind autoscaling, and measure the two things that are unique to
GPU inference: **cold start time** (model weights are gigabytes, not megabytes) and
**concurrency vs batch size** behaviour under load. Scale to zero and time the recovery.

**Deliverable:** A cold-start measurement and a load-vs-latency curve showing where your
deployment falls over.
**Post:** "Cold starts are the hard problem in GPU autoscaling" — with numbers.

---

## Stage 5 · Capstone

One deployment that proves the whole stack. Suggested shape: **a real-time voice or chat endpoint
with a documented latency budget**, deployed multi-region-aware, with:

- a stated SLO (e.g. P95 TTFT < 300ms end-to-end)
- an optimization log showing what you tried and what each change bought you
- a cost model in $/1M tokens at three traffic levels
- an honest write-up of what you'd do differently

This artifact is the thing you show in an interview. It demonstrates all four of your goals at
once: systems depth, production shipping, hireable evidence, and public writing.

---

## GPU spend plan

You said rented cloud GPUs + AWS. Use both, but for different jobs:

| Use | Provider | Rough rate | Why |
|---|---|---|---|
| Labs 04–06, throwaway experiments | RunPod / Lambda / Vast | ~$2.90/hr H100 SXM (verified 2026-10-19; see labs/lab-03-spec-sheet/prices.json) | Cheapest per hour, per-second billing, fastest to get a shell |
| Modal | serverless GPU | pay-per-second | Best for cold-start experiments (Lab 07) — that's their whole thesis |
| Capstone + anything you'd show an AWS-shaped employer | AWS g6e / p5 | $$$ | Plays to your SA-Pro credential; do the *architecture* here, not the iteration |

**Hard rule: never iterate on AWS on-demand GPU pricing.** Develop on the cheap providers,
then port the finished thing to AWS once. Estimated total spend for the full 5 weeks:
**$120–250** if you're disciplined about destroying instances.

Log everything in `benchmarks/spend.csv`.

---

## Progress

- [x] W1 · Ch 0–1 · Lab 01
- [x] W2 · Ch 2–3 · Labs 02–03 — Lab 03 assignments outstanding
- [ ] W3 · Ch 4–5 · Labs 04–05
- [ ] W4 · Ch 6–7 · Labs 06–07
- [ ] W5 · Capstone
