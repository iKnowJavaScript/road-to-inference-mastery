# Ch 2 — Models

*The hardest chapter in the book. Read it, then this. The payoff is section 2.4, where the
hand-waving stops and you can prove which resource is the bottleneck.*

---

## What is actually inside the 16 GB

In the Chapter 0 note I said a model is "16 GB of numbers." Chapter 2 tells you what those numbers
are arranged into.

A **node** takes some numbers in, multiplies them by weights, adds a bias, and passes the result on.
A **layer** is a group of nodes that all do this independently. A network is layers feeding layers.
That's it — the whole idea is 1950s-old.

An LLM stacks dozens to hundreds of layers, and the weights split roughly like this:

| Component | Share of the weights | What it does |
|---|---|---|
| **Feed-forward layers** (the MLP) | the majority | the bulk of the "thinking" |
| **Attention layers** | second largest | relating tokens to each other |
| normalization, activations | a rounding error | housekeeping |

Worth internalizing: **most of your 16 GB is plain matrix multiplication, not attention.** Attention
gets all the research attention (sorry) because it's the *complicated* part and the part that scales
badly — but in raw bytes read per token, the feed-forward layers dominate.

## Why activation functions have to exist

This is the most elegant argument in the chapter and it's easy to skim past.

Matrix multiplication is composable: multiplying a vector by matrix A then matrix B is the same as
multiplying it by the single matrix (A×B). So a stack of 100 purely linear layers **collapses into
one layer.** All that depth would buy you nothing — mathematically it *is* one layer.

So you break the linearity between layers with a non-linear function. **ReLU** is the simplest:
if x > 0 return x, else return 0. That's the entire function. Others (SiLU, Swish, SwiGLU) are
variations on the same shape — squash the negatives, keep the positives.

They're chosen to be cheap to compute and differentiable enough to train through. They exist for one
structural reason: **without them, depth is an illusion.**

## Attention, plainly

Attention is how a token gets to look at other tokens. The book's example: in *"I decided to write
a book because I thought it would be easy, but it was actually hard,"* attention is what connects
"it" to "writing a book."

Three inputs, and the names are worse than the idea:

- **Q (query)** — the token doing the looking. "What am I looking for?"
- **K (keys)** — every previous token's advertisement of itself. "Here's what I am."
- **V (values)** — every previous token's actual content. "Here's what you get if you pick me."

Each Q is compared against every K to produce scores, the scores become weights, and the weights mix
the Vs together. Like a soft database lookup: instead of fetching one row, you fetch a weighted blend
of all of them.

**Multi-head** means this runs several times in parallel per layer, with different learned weights,
so different heads can specialize — one tracks subject-verb agreement, another tracks what "it"
refers to.

**Why it's quadratic:** every token compares against every previous token. 1,000 tokens → a million
comparisons. 10,000 tokens → a hundred million. Cost grows with the *square* of sequence length.

**Why it isn't, in practice:** the **KV cache**. K and V for token 500 don't change when token 501
arrives (causal attention — nothing can depend on tokens that come later). So you compute them once
and keep them. Now generating each new token is a linear-time operation against the cache instead of
a quadratic re-computation.

The KV cache is built during prefill, read and appended during decode, and lives in GPU memory
alongside the weights — competing with them for space. That competition is Chapter 5.3.

## The detail you already discovered

Section 2.2 spells out what a forward pass actually emits, and you found this the hard way with
Qwen3 last week:

The output layer produces a **logit for every token in the vocabulary** — typically 100,000+ numbers.
Normalize those into probabilities, then *sample* one. The knobs:

- **Temperature** — adjusts the logits before normalizing. Lower = more predictable.
- **Top-k** — keep only the k most likely, renormalize among them.
- **Top-p** — keep the smallest set whose probabilities sum to p.

Temperature 0 or top-k 1 makes it deterministic: always take the highest-probability token.

Note where this sits: **sampling is a tiny, cheap step bolted onto the end of an enormous matmul.**
When you set `temperature`, you are not changing the model's work at all — you're reweighting a list
it already produced. That's why temperature is free and quantization isn't.

## Mixture of Experts, and the trap in it

**MoE** replaces one giant matrix in the feed-forward layers with hundreds of small ones (the
*experts*), plus a tiny **router** that picks a few per token, per layer.

Qwen3-235B-A22B: 235B total parameters, but only **22B active** for any given token. The router picks
8 of 128 experts at each of 94 layers, for every single token.

Why you'd care: fewer active parameters means fewer bytes read per token, which by Chapter 0's
arithmetic means faster generation. A 235B model that reads like a 22B model.

**And here's the trap, which the book states in one easily-missed sentence:**

> in batched inference on production servers, different requests activate different experts, and you
> should expect almost all of the model parameters to be active at any given time

Your single laptop request touches 22B. A production batch of 32 requests, each routing to different
experts at every layer, collectively touches **nearly all 235B**. The efficiency you measured alone
evaporates under load.

That is a beautiful example of why Chapter 1 comes first. "Is this model efficient?" has no answer
until you say what your traffic looks like. Same weights, same hardware — a 10× difference in
effective size depending on whether you're one user or a hundred.

*(Getting the win back at scale requires Expert Parallelism — Chapter 5.4.2.)*

---

# 2.4 — The part that makes the rest provable

Everything above is description. This section is the tool.

## Two numbers per GPU

- **Compute** — floating-point operations per second (FLOPS)
- **Memory bandwidth** — bytes per second it can pull from its own memory

Divide them and you get the **ops:byte ratio** — how many operations the GPU must perform per byte
it reads in order to keep both resources busy.

```
H100:  989 TFLOPS ÷ 3.35 TB/s = 295 ops per byte
```

**An H100 needs 295 operations for every byte it fetches, or something is idle.**

## Two numbers per algorithm

For any given calculation, **arithmetic intensity** is the same ratio measured over one execution:

```
arithmetic intensity = total operations ÷ total bytes moved
```

Then compare:

| | Verdict | Meaning |
|---|---|---|
| intensity **>** ops:byte | **compute bound** | you're using the math units fully; memory has spare capacity |
| intensity **<** ops:byte | **memory bound** | the math units are idle waiting for data |

This is the whole roofline model. It's a single division and a comparison, and it tells you which
optimizations can possibly help. **If you're memory bound, no amount of compute optimization does
anything.** That sentence justifies half of Chapter 5.

## Working the book's example in full

The book shows this as figures. Here it is as arithmetic, so you can check it yourself.

One decode step of standard attention. Sequence length **N = 4096**, head dimension **d = 128**,
FP16 so **2 bytes** per value. The algorithm is three lines:

```
S = Q·Kᵀ          read Q,K (2Nd)     write S (N²)      compute 2N²d
P = softmax(S)    read S (N²)        write P (N²)      compute ~N²
O = P·V           read P (N²), V(Nd) write O (Nd)      compute 2N²d
```

Add up the memory traffic and the operations:

```
memory  = 2 × (4Nd + 4N²) bytes = 138.4 MB
compute = 4N²d + N²             = 8.61 GFLOP

arithmetic intensity = 8.61e9 ÷ 138.4e6 = 62
```

**62 against the H100's 295.** Attention decode is memory bound by a factor of 4.8 — and now you've
proven it rather than been told it.

## The thing the book leaves on the table

Look at what happens as sequence length grows:

```
AI = N(4d+1) / (8(d+N))     →     (4d+1)/8  ≈  d/2   as N gets large
```

For d = 128 that limit is **64.1**. At N = 4096 you're already at 62.

**Arithmetic intensity for standard attention is set by head dimension, not sequence length.** Longer
context does not move it. Head dimension is ~128 in essentially every modern model. So standard
attention is *structurally* memory-bound on every current datacenter GPU, and no amount of prompt
engineering, batching, or context management changes that number.

You cannot optimize your way out of this by changing how you use the model. You have to change the
algorithm.

## Which is exactly what FlashAttention does

Look again at where those 138 MB go. The N² terms — writing S, reading S, writing P, reading P —
are **97% of the memory traffic**. Intermediate results, written out to memory and immediately read
back in.

FlashAttention's move is to never let S and P leave the chip's fast on-die memory. Same math, same
answer, but the only traffic is Q, K, V in and O out:

```
                     memory      arithmetic intensity    on an H100
standard             138.4 MB           62                MEMORY bound
FlashAttention         4.2 MB         2,052               COMPUTE bound
                                       ↑ 33×
```

**FlashAttention doesn't just make attention faster. It moves it across the roofline.** A 33× swing
in arithmetic intensity, achieved without touching a single FLOP of the actual computation — purely
by not making round trips to memory.

That's why the book says FlashAttention is tens of thousands of lines of hand-written kernel code
per GPU generation. It isn't clever math. It's ruthless memory choreography, and it has to be
rewritten for H100 and again for B200 because the on-chip memory sizes differ.

And it's why the two strategies in 2.5 are what they are:

- **Better implementations** (FlashAttention, PagedAttention) — lossless, same answer, less traffic.
  Bounded by the fact that attention is still O(N²) in compute.
- **New algorithms** (sliding window, linear, compressed, multi-latent attention) — change the
  complexity itself, at some cost in quality. Sliding window turns O(N²) into O(N·w) by simply not
  attending past w tokens back.

---

## Words you just met

- **Matmul** — matrix multiplication. The fundamental operation; almost everything else is bookkeeping.
- **Activation function** (ReLU, SiLU, SwiGLU) — the non-linearity between layers. Without it, depth collapses.
- **Hidden state** — a layer's output, on its way to the next layer.
- **Embedding** — a token converted into a vector of numbers with semantic meaning.
- **Q, K, V** — query (what I'm looking for), keys (what everyone advertises), values (what you actually get).
- **Head / multi-head** — one attention operation; several run in parallel per layer.
- **Causal mask** — the rule that a token may only attend backwards. It's what makes the KV cache valid.
- **Logits** — one raw score per vocabulary token, produced by every forward pass.
- **MoE / expert / router** — many small matrices instead of one big one; a tiny model picks which to use.
- **Ops:byte ratio** — a GPU's operations-per-byte balance point. H100: 295.
- **Arithmetic intensity** — an algorithm's operations-per-byte. Compare to ops:byte for the verdict.
- **Roofline** — the chart of those two facts. Diagonal = bandwidth ceiling, flat = compute ceiling.
- **FlashAttention** — attention that keeps intermediates on-chip. 33× the arithmetic intensity.
- **PagedAttention** — KV cache stored in fixed blocks with a lookup table, so it needn't be contiguous.

## Check yourself

1. Why would a 100-layer network with no activation functions be exactly as capable as a 1-layer one?
2. Attention is quadratic in sequence length. Why is decode nonetheless linear in practice, and what
   property of causal attention makes that legal?
3. Your model shows an arithmetic intensity of 62 on an H100 (ops:byte 295). Someone proposes
   upgrading to a GPU with 2× the FLOPS and the same bandwidth. What speedup do you get?
4. An MoE model activates 22B of 235B parameters. Why might your production deployment see none of
   that benefit?

## Your measurement

Lab 02 turns this section into a tool. Fill in after running it:

- Model: ______ · Parameters: ____ B · Layers: ____ · Head dim: ____
- GPU: ______ · ops:byte = ____
- Decode arithmetic intensity: ____ → **bound by: ____**
- Theoretical ceiling, single user: ____ tok/s
- Best perceived TPS you actually measured in Lab 01: ____ tok/s
- **Gap between ceiling and reality: ____×** ← everything left in this book lives in that gap
