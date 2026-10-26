# Ch 3 — Hardware

*Read the chapter, then this. After Lab 02 this chapter stops being trivia: you already know why
you care about exactly two numbers on a spec sheet.*

---

## What a GPU actually is

A CPU is built to do complicated things in sequence. A GPU is built to do **one simple thing to
thousands of pieces of data at once**. Since inference is a long chain of matrix multiplications —
the same operation, applied across enormous grids of numbers — the fit is almost embarrassing.

Inside, the hierarchy goes:

```
GPU
 └─ Streaming Multiprocessors (SMs)       — an H100 has 132
     ├─ CUDA Cores        operate on single numbers
     ├─ Tensor Cores      operate on matrices  ← this is the one that matters
     └─ Special Function Units (SFUs)   fast sin, cos, log, exp
```

"Cores" means something different here than on a CPU. The number you care about is **Tensor Core**
throughput, because Tensor Cores do **MMA** — Matrix Multiply and Accumulate: multiply A by B, add
C, store as D. That single instruction is what a neural network is made of.

SFUs aren't decoration — softmax needs them, and softmax is in every attention call. But they don't
set your ceiling.

## Reading the compute number without being lied to

Spec sheets quote FLOPS two ways, and the difference is a factor of two:

- **Dense** — every element of the tensor is used.
- **Sparse** — assumes 2:4 structured sparsity, where half the values are zero and the hardware skips
  multiplying by them.

**Inference is dense.** Always read the dense figure. The sparse number is usually (not always)
exactly double, which is why vendor marketing loves it.

Second rule: **FLOPS roughly double each time you halve precision.** A GPU doing 1 PFLOPS at 16-bit
does ~2 PFLOPS at 8-bit and ~4 at 4-bit. So a FLOPS comparison is meaningless unless both numbers
are at the same precision *and* both are dense. Two independent ways to be off by 2×, and they
compound to 4×.

> This is why the roofline tool in Lab 02 ships bf16 dense numbers and the book's tables quote FP8
> dense. They disagree by exactly 2× and both are correct. Check which one you're holding.

## Memory, and the two kinds of it

**VRAM** is the GPU's own memory — HBM3, HBM3e, or HBM4 depending on generation. Tens to hundreds of
gigabytes. It's **DRAM**: large, off-chip, comparatively slow.

**SRAM** is on-chip, measured in KB and MB, and much faster. On a GPU it shows up as cache:

| | What it is | H100 |
|---|---|---|
| L0 | instruction cache for one Tensor Core | — |
| L1 | shared memory per SM | 256 KB per SM |
| L2 | global, shared across all SMs | 50 MB total |

**This is where FlashAttention lives.** Chapter 2's note showed that FlashAttention wins by never
writing the intermediate S and P matrices out to memory. *This* is the memory it avoids — it keeps
them in L1/SRAM instead of making the round trip to VRAM. And it's why FlashAttention has to be
rewritten per GPU generation: the SRAM budget changes, so the tiling has to change.

Two consequences of VRAM size:

- It caps model size. Not enough for the weights → **OOM**, the model won't load at all.
- The book's rule: hold the weights **plus at least 50% headroom** for the KV cache. More for long
  context, big batches, or video. Not enough headroom → slow, or OOM under load.

## The one-line hardware selection rule

The whole chapter reduces to this, and it only makes sense because you did Lab 02:

| Your bottleneck | Buy more | Example |
|---|---|---|
| LLM **decode** (tokens/sec) | **memory bandwidth** | H200 over H100 |
| LLM **prefill** (TTFT) | **FLOPS** | — |
| image / video generation | **FLOPS** | — |

## The H200 is the cleanest experiment on the market

Look carefully at the Hopper table:

| | FP8 dense | VRAM | Bandwidth |
|---|---|---|---|
| H100 | 1,979 TFLOPS | 80 GB | 3.35 TB/s |
| H200 | **1,979 TFLOPS** | 141 GB | **4.8 TB/s** |

**Identical compute.** The H200 is a pure bandwidth-and-capacity upgrade with not one extra FLOP.
Which means you can predict its effect exactly, from Chapter 2, before anyone benchmarks it:

- **Decode: 4.8 ÷ 3.35 = +43%.** Decode is bandwidth bound, bandwidth went up 43%, done.
- **Prefill: +0%.** Prefill is compute bound and compute didn't change.
- **ops:byte falls from 295 to 206.** So the batch size you need to stop being memory bound drops
  from 296 to 206.

That last one is the non-obvious one, and it's genuinely useful: **the H200 generates faster *and*
becomes efficient at a smaller batch.** Both effects come from the same spec change. If your product
can't fill a batch of 296 — a latency-sensitive voice product, say — the H200 helps you twice over.

If you want one example to prove you understood Chapter 2, it's this one.

## Generations, decoded

**Letter = architecture. Number = size within it.** The letter is the meaningful part.

| Arch | Named for | Examples | What it brought |
|---|---|---|---|
| Turing | Alan Turing | T4 | legacy; still in low-traffic systems |
| Ampere | André-Marie Ampère | A10, A100 | **no FP8** |
| Ada Lovelace | Ada Lovelace | L4, L40, L40S | FP8, but **no NVLink** |
| Hopper | Grace Hopper | H100, H200 | FP8, 4th-gen Tensor Cores, FlashAttention 3 |
| Blackwell | David Blackwell | B200, B300 | **FP4** + microscaling (MXFP8/MXFP4/NVFP4), FlashAttention 4 |
| Rubin | Vera Rubin | — | 2026: HBM4, and **CPX** (below) |
| Feynman | Richard Feynman | — | 2028 |

Two things worth pulling out:

**Lovelace has no NVLink, and that's disqualifying at scale.** An 8-GPU Hopper or Blackwell node uses
NVLink to split one model across GPUs efficiently. Lovelace cards can't — they must run individually,
or via pipeline parallelism, which is the inefficient option. The book's verdict is blunt: for the
same memory footprint, a **MIG slice of an H100 beats an L40**, with far more compute and bandwidth.
The L4 still earns its place for genuinely small work — embeddings, computer vision.

**Rubin's CPX is disaggregation cast in silicon.** The CPX is a *separate chip* built for
compute-bound work like prefill. Chapter 5.5 will teach you disaggregation as an infrastructure
technique: split prefill and decode onto independently scaling pools because they have opposite
bottlenecks. NVIDIA is now building that split into the hardware. Read that as a vote of confidence:
the prefill/decode divide isn't a quirk of today's software, it's structural enough to etch.

## Interconnect, and a unit trap that will fool you

Inside a node (8 GPUs):

- **NVLink** — point-to-point GPU↔GPU. 900 **GB/s** on Hopper, 1,800 **GB/s** on Blackwell.
- **NVSwitch** — all-to-all coordination layered on top.

Between nodes:

- **InfiniBand** — up to 400 **Gb/s** per NIC. (Ethernet maxes at 100 Gb/s per NIC.)

Read those units again. **NVLink is quoted in gigaBYTES per second; InfiniBand in gigaBITS.**

```
NVLink (Hopper)   900 GB/s  =  7,200 Gb/s
InfiniBand            400 Gb/s
                      ───────────────────
                      18× slower
```

Not 2.25×. **Eighteen times.** The book calls InfiniBand "much slower" and "an order of magnitude" —
which is right, and easy to under-read if you skim the numbers without converting.

This single fact is why the whole 8-GPU-node boundary matters so much, why multi-node inference is a
different discipline from multi-GPU inference, and why NVIDIA sells the **NVL72** — 72 Blackwell GPUs
and 36 Grace CPUs in one rack, all on NVLink, specifically to push that cliff out from 8 GPUs to 72.

**Grace CPUs** are the related trick on the CPU side: NVLink Chip-to-Chip gives 900 GB/s between CPU
and GPU memory instead of PCIe. That matters when you want to offload KV caches or LoRA weights to
the much larger pool of CPU memory and pull them back fast — which is Chapter 5.3 territory.

## MIG: when the GPU is too big

The opposite problem. A 3B model cannot keep an H100 busy, even at large batch sizes. Rather than
reaching for older, weaker hardware, **MIG** (Multi-Instance GPU) splits an A100/H100/H200/B200 into
up to **7** slices, each getting its own share of compute, VRAM, CPU, RAM, storage and network.

Why seven, which is a deeply un-computer number? Because compute slices are made of SMs, and an SXM
H100 has **132 SMs** — not a power of two. Seven equal slices is the best clean division; the
leftover SMs sit idle.

(An H100 has 8 memory slices and 7 compute slices, which is why a 3-slice MIG gets ~3/7 of the
compute but can reach ~half the VRAM.)

## Everyone else

The book's survey, boiled down to the bet each one is making:

| The bet | Who | Product |
|---|---|---|
| **Memory bandwidth** — attack decode directly | Cerebras, Groq | WSE-3, LPU |
| **Power efficiency** — cheaper to operate | Furiosa, Qualcomm | RNGD, Cloud AI 100 |
| **Platform integration** — bundled with the cloud | AWS, Google | Inferentia/Trainium, TPU |
| **Competitive general GPU** | AMD | MI350 |
| **ASIC for transformers specifically** | Etched | Sohu |

And the three walls they all hit: **software** (no CUDA means rebuilding the entire stack),
**manufacturing**, and **distribution**.

That first one is the moat. Everything in Chapter 4 — vLLM, SGLang, TensorRT-LLM, FlashAttention —
assumes CUDA. A competitor with better silicon still has to reproduce a decade of kernel work before
anyone can use it.

*Worth noting for you specifically:* AWS Inferentia/Trainium is the one on that list your existing
credentials touch. It's also the one where the software gap bites hardest — Neuron SDK rather than
CUDA, which means much of this book's tooling doesn't transfer.

## Local inference

| Advantages | Weaknesses |
|---|---|
| Zero network latency (saves 10s–100s of ms) | Hardware is a fraction of datacenter speed |
| No dependency on connectivity or server load | Thermal limits (worse cooling than a datacenter) |
| Data never leaves the device | Fragmented hardware/software matrix |
| Free for the developer | Destroys battery life |

The interesting structural point: **Apple leads desktop inference**, because M-series chips use
unified memory, so the GPU can address far more memory than a discrete card — just at lower
bandwidth. RTX 5090: 32 GB, fast. M3 Ultra: much more memory, slower.

Which is the capacity-versus-bandwidth tradeoff from this chapter, appearing again at the other end
of the market. Your MacBook Air is on the far end of that same curve: enough memory to *load*
surprising things, nowhere near the bandwidth to serve them.

---

## Words you just met

- **SM (Streaming Multiprocessor)** — a GPU's unit of compute. H100: 132 of them.
- **Tensor Core** — matrix-math unit. The one whose FLOPS you quote.
- **MMA** — multiply two matrices, add a third. The core instruction of inference.
- **Dense vs sparse FLOPS** — dense is real for inference; sparse assumes half the values are zero.
- **VRAM / HBM3, HBM3e, HBM4** — the GPU's own DRAM. Caps model size.
- **SRAM / L1 / L2** — on-chip cache. Where FlashAttention keeps its intermediates.
- **OOM** — out of memory. The model won't load, or dies under load.
- **NVLink / NVSwitch** — intra-node GPU interconnect (GB/s). Lovelace has none.
- **InfiniBand** — inter-node interconnect (Gb/s). ~18× slower than NVLink. Mind the units.
- **Node** — 8 GPUs. The boundary where things get much harder.
- **NVL72** — a rack of 72 Blackwell GPUs on NVLink, pushing that boundary out.
- **MIG** — splitting one big GPU into up to 7 instances.
- **CPX** — Rubin's separate prefill chip. Disaggregation in hardware.
- **Grace / Vera** — NVIDIA's ARM CPUs, NVLink-connected to the GPU at 900 GB/s.
- **SXM vs PCIe** — form factors. SXM has more bandwidth and real NVLink. Check which you rented.

## Check yourself

1. A vendor advertises "4 petaFLOPS." Name the two independent questions you must ask before that
   number means anything, and the worst-case factor you could be off by.
2. The H100 and H200 have identical FLOPS. Predict the effect of switching on (a) TTFT, (b) tokens
   per second, (c) the batch size needed to saturate the GPU.
3. Why is an 8-GPU node a meaningful boundary rather than an arbitrary packaging choice?
4. You're serving a 3B TTS model and someone hands you a whole H100. What does Chapter 3 suggest,
   and why isn't the answer "use an L40S instead"?
5. Rubin ships a separate chip for prefill. What does that tell you about the prefill/decode split
   that Chapter 2 described?

## Your measurement

**There is no single answer here, and that's the point.** The model, the precision and the batch
size are *yours to choose* — they describe a product you'd actually build. Change the batch size and
a different GPU wins. So: pick a scenario, say what it is out loud, then read the table.

### Worked example — so you can see the shape of an answer

**Scenario:** a chat product serving Qwen3-8B at fp8. Humans read at roughly 40 tok/s, and I
measured ~21 tok/s per user through a shared API, so batch 32 is a realistic operating point —
enough concurrency to be economical, not so much that each user crawls.

```
node tco.mjs --model Qwen/Qwen3-8B --bits 8 --batch 32
```

| | |
|---|---|
| Model · precision · batch | Qwen3-8B · fp8 · 32 |
| Cheapest $/M tokens | **$0.062** on the H100 SXM (13,088 tok/s at $2.90/hr) |
| Dearest in the table | **$0.089** on the H100 PCIe · **spread 1.44×** |
| Price per TB/s-hour, cheapest | **$0.52** — A100 SXM *(but no FP8; see below)* |
| Price per TB/s-hour, dearest | **$1.25** — H100 PCIe |
| Lab 02 ceiling | **409 tok/s** single-user at fp8 (205 at fp16) |
| Lab 01 measured | **21 tok/s** through OpenRouter |
| Gap | **~19×** |

Two things that only show up once you've written it down:

**The cheapest bandwidth isn't the cheapest tokens.** The A100 is $0.52 per TB/s-hour against the
H100's $0.87 — a 40% discount on the exact resource that bounds decode. But it has no FP8 Tensor
Cores, so it must move 16.4 GB per token where the H100 moves 8.2. The discount and the penalty
very nearly cancel, and the H100 still wins. *Hardware choice and precision choice are one choice.*

**The spread changes with batch size, because the binding resource changes.** At batch 1 and batch
32 everything is memory bound, so $/M tokens tracks price-÷-bandwidth and the spread is 1.44×. At
batch 296 everything is compute bound, it tracks price-÷-FLOPS instead, and the spread widens to
2.1× with a different ordering. **"Which GPU is cheapest" has no answer until you fix the batch
size** — which Chapter 1 told you is a product decision.

### The wall this exposes

Lab 02 said: on an H100 you need a batch of about **296** to stop being memory bound. (That figure
is the same at fp8 and fp16 — FLOPS double exactly as bytes halve, so the bar doesn't move. See the
note below.) Now ask whether you can actually get there, at 4096-token context:

| | fp16 | fp8 |
|---|---|---|
| weights | 16.4 GB | 8.2 GB |
| usable VRAM (~90% of 80) | 72.0 GB | 72.0 GB |
| free for KV cache | 55.6 GB | 63.8 GB |
| ÷ 0.604 GB per sequence | | |
| **max batch that FITS** | **92** | **105** |
| batch needed to saturate | 295 | 296 |
| how far you get | **31%** | **35%** |

**You run out of memory at roughly a third of the batch size you need.** On a single H100 at
4096-token context you *cannot* reach the compute-bound regime — not because of compute or
bandwidth, but because the KV cache fills the card first. At batch 296 the cache alone would be
**179 GB: twenty-two times the size of the model**, on an 80 GB card.

**What quantization actually buys you here** — and it is not what you'd guess. Going fp16 → fp8
does *not* lower the saturation bar, because the FP8 Tensor Cores are twice as fast, so ops:byte
rises from 295 to 591 at the same moment the bytes per weight halve. The two cancel. What it does
buy is (a) double the throughput at any given batch, and (b) 8.2 GB of weight memory handed back to
the KV cache, which lifts the batch that *fits* from 92 to 105. Quantization helps twice over, just
never by moving the bar.

Neither lab says this alone. Lab 02 gives the batch you need; Lab 03 gives the memory you have.
Together they say the real constraint on a single-GPU deployment is **the KV cache**, which is
exactly why Chapter 5.3 is an entire section about where to put it.

### Now do your own

Pick a different scenario and fill in the same table — a voice agent needing 60+ tok/s per user
(so a small batch), or an overnight batch job where nobody is waiting (so the largest batch that
fits). Write down the scenario first. The numbers only mean something next to it.

- **Scenario:** ______
- Model · precision · batch: ______
- Cheapest $/M tokens: ______ on ______
- Dearest: ______ on ______ · spread ____×
- Price per TB/s-hour: cheapest $______ · dearest $______
- Lab 02 ceiling ____ tok/s · Lab 01 measured ____ tok/s · gap ____×
- Max batch that fits in VRAM: ____ · batch needed to saturate: ____ · **can I get there?** ____
