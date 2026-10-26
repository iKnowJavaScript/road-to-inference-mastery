# Lab 02 — Roofline

**Chapter:** 2.4 · **GPU required:** no · **Cost:** $0 · **Time:** 45–60 min

Chapter 2.4 gives you a test that decides which optimizations can possibly work. This turns it into
a tool you point at real models.

```bash
cd labs/lab-02-roofline
node roofline.mjs --model Qwen/Qwen3-8B --gpu h100
```

It fetches the model's `config.json` straight from Hugging Face — the file the book points at in
2.2.1 — and computes everything from the real architecture. No dependencies, Node 18+.

| Flag | Default | |
|---|---|---|
| `--model` | required | any public HF model id |
| `--gpu` | `h100` | `h100`, `h100_pcie`, `h200`, `a100`, `l40s`, `b200` |
| `--bits` | `16` | weight precision — try `8` and `4` |
| `--batch` | `1` | requests batched together |
| `--seq` | `4096` | sequence length for prefill and attention |

## The four things it tells you

**1. The GPU's balance point.** `989 TFLOPS ÷ 3.35 TB/s = 295 ops per byte`. Below that ratio,
something is idle.

**2. Where decode sits.** At batch 1, fp16, arithmetic intensity is **1.0** — against a requirement
of 295. Your GPU is 295× off balance. This is not a small inefficiency; it's the defining fact of
LLM serving.

**3. The batch size that fixes it.** For fp16 on an H100: **296**. That's the number that explains
your entire Lab 01 sweep — at concurrency 16 you were nowhere near saturating anything, which is why
total TPS was still climbing steeply when you stopped.

**4. FlashAttention's actual mechanism.** Standard attention moves 138 MB and lands at AI 62 (memory
bound). FlashAttention moves 4.2 MB and lands at AI 2,052 (compute bound). **Identical math, 33× the
arithmetic intensity, opposite side of the roofline.**

## Assignments

**1. Reproduce the book.** Run with `--seq 4096` and confirm the attention kernel reports **62**,
matching section 2.4.2. If your tool disagrees with the book, one of you is wrong — find out which.

**2. Close the loop on Lab 01.** Run it for a model you actually benchmarked. Compare the
single-user ceiling to your best measured perceived TPS.

> Qwen3-8B on an H100: ceiling **205 tok/s**. You measured **21 tok/s** through OpenRouter.
> A 10× gap. Some is quantization and better hardware working *for* you; much more is batching,
> queueing and network working *against* you. Write the number down — it's the size of the
> territory the rest of the book covers.

**3. Find the batch-size cliff.** Sweep `--batch 1 8 32 128 296 512` and watch the verdict flip.
Then re-read your Lab 01 sweep table. You measured the left-hand edge of a curve that keeps going.

**4. Quantization as a roofline move.** Same model at `--bits 16`, `8`, `4`. The single-user ceiling
doubles each time. The saturation batch **doesn't move** — work out why before reading on.

> Because the FP8 Tensor Cores are twice as fast as the bf16 ones, ops:byte rises from 295 to 591 at
> the same moment bytes-per-weight falls from 2 to 1. The two effects cancel exactly. Quantization
> doubles your throughput and frees weight memory for more KV cache; it does not lower the bar.
>
> Using one precision's FLOPS with another's byte count is the easiest mistake to make here — and
> it's the bug this tool shipped with. Check which precision's TFLOPS you're holding.

This is Chapter 5.1 arriving early.

**5. The MoE trap.** Run a dense 8B, then `Qwen/Qwen3-30B-A3B`. Note total vs active parameters and
the single-user ceiling. Then re-read the MoE paragraph in your Ch 2 note about what happens under
production batching — and say what you'd expect the *effective* active parameters to be at batch 64.

## What to write up

**"The number that explains LLM serving is 295."** One GPU spec ratio, and out of it falls: why
batching exists, why quantization helps twice over, why FlashAttention was worth ten thousand lines
of kernel code, and why your single-user latency has a hard floor. Lead with the batch-296 result —
most people have never seen that number and it reframes everything.

## Caveats

- **Parameter counts are estimates** from `config.json`, assuming a SwiGLU-style MLP. Expect a few
  percent of error versus the real checkpoint. Fine for a roofline; don't quote them as fact.
- **GPU specs in the file are dense numbers**, not the "with sparsity" figures vendors headline.
  Verifying that table against vendor spec sheets is Lab 03.
- **This is a ceiling, not a prediction.** Real systems never reach the roofline. The tool tells you
  which wall you're pressed against, not how fast you'll actually go.
