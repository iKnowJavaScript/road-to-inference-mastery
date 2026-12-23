# Road to Inference Mastery

<p align="center">
  <img src="assets/inference-engineering-cover.jpg" alt="Inference Engineering by Philip Kiely, book cover" width="260">
</p>

> ### 👉 New here, or coming back after a break? Open **[START-HERE.md](START-HERE.md)**.
> It tells you which file to open, in what order, day by day. Ignore everything else until it
> sends you there.

---

This is my journey into **inference engineering** — making generative AI models fast,
cheap, and reliable in production.

Primary text: *Inference Engineering* by Philip Kiely (Baseten, 2026). Every chapter gets a
companion note and a hands-on lab with real measurements.

**Write-ups:**
- [I rented an H100 to find out what a shared API was hiding](https://dev.to/kingkonsole/i-rented-an-h100-to-find-out-what-a-shared-api-was-hiding-1afh)
  (Chapter 4: serving Qwen3-8B with vLLM, batching measured end to end)
- [I tested 5 inference techniques on one H100. My own benchmark got the best one backwards.](https://dev.to/kingkonsole/i-tested-5-inference-techniques-on-one-h100-my-own-benchmark-got-the-best-one-backwards-3o2m)
  (Chapter 5: FP8, speculative decoding, prefix caching, chunked prefill, measured A/B)

## What's in here

| Folder | What it holds | When you need it |
|---|---|---|
| **`START-HERE.md`** | The day-by-day plan for the current week | Always. This is the door. |
| `notes/` | One companion note per chapter — explains the machinery under the chapter and goes past it | After reading each chapter |
| `labs/` | Hands-on work. Each lab is runnable and produces real measurements | Every week |
| `benchmarks/` | The numbers your labs produce, plus `spend.csv` for GPU costs | Automatic — labs write here |
| `glossary.md` | Terms in plain language, added as you meet them | Whenever a word won't stick |
| `ROADMAP.md` | The full 5-week plan and GPU budget | When you finish a week |

## The four rules

1. **No chapter note without a number you measured yourself.** Every note ends with a blank waiting
   for your data. The reading is what you were told; the number is what you know.
2. **Read the chapter, then the note, then do the lab.** The notes assume you've just read the
   chapter and deliberately go beyond it.
3. **Publish before it feels ready.** Building in public is a goal, not a reward for finishing.
4. **Log every GPU hour** in `benchmarks/spend.csv`. Inference engineering is economics as much as
   it is systems — a technique that's 20% faster and 3× the cost is not a win, and you'll only
   know that if you've been writing the cost down.

## Progress

Started 2026-08-25 · Week 1 of 5 · see [START-HERE.md](START-HERE.md) for this week,
[ROADMAP.md](ROADMAP.md) for the rest.
