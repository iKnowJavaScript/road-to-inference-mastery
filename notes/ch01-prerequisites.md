# Ch 1 — Prerequisites

*Read the chapter first. This note goes past it in two places: what the metrics are actually
measuring underneath, and why cost and speed are the same dial.*

---

## The point of the chapter

Chapter 0 was about machinery. Chapter 1 is about the decision that comes before you touch any
machinery: **what does "fast enough" mean for the thing you're building?**

Kiely's framing is that optimization means picking the best option from a range — so it's
meaningless until you've defined "best." His analogy: NFL players aren't the biggest, fastest, or
strongest humans alive. They're tuned for a position. A sumo wrestler is bigger, a sprinter is
faster, a powerlifter is stronger, and none of them can play the position.

The line worth keeping: **the more constraints you can introduce, the better the outcome.** In most
architecture work constraints feel like a tax. Here they're the raw material. "This is a
voice agent, so anything past 300 milliseconds sounds like a bad phone line" is a *gift* — it tells
you which of the six techniques to use and which to ignore.

Five things you need answers to before renting a GPU:

1. **Which model?**
2. **How do inputs arrive and how must outputs be shaped?**
3. **Latency budget** — end to end, how fast must the product respond to a user's action?
4. **Unit economics** — what's sane per request, per user, per month?
5. **Usage patterns** — how many people at once, and does that change through the day?

---

## Renting tokens vs renting machines

Two ways to get a model into your product:

**Shared inference** — call somebody's public API, pay per million tokens. Your traffic mixes with
everyone else's on their GPUs.

**Dedicated deployment** — rent GPUs, run the model yourself, pay per hour whether or not anyone
is using it.

| | Shared | Dedicated |
|---|---|---|
| You pay for | Tokens consumed | Hours the GPU exists |
| Cost curve | A straight line up | High floor, then much cheaper per unit |
| When idle | Costs nothing | Costs full price |
| Control over speed | None | Total |
| Your uptime | Capped by theirs | Yours to win or lose |
| Startup delay | None, always warm | **Cold starts** — a fresh machine spends 30s–5min loading gigabytes of weights before it can answer anything |

That last row is the one that surprises people from a web background. Scaling up a stateless web
service is near-instant. Scaling up a model server means moving 16+ GB onto a GPU first. Elasticity
is *expensive* here, which is why Chapter 7 spends so long on it.

Move to dedicated for exactly three reasons:

- **Scale** — enough volume that per-GPU beats per-token.
- **Specialization** — a custom or fine-tuned model, or latency/uptime requirements the API can't meet.
- **Orchestration** — several models in a pipeline, where the network hops between them dominate.

And Kiely's caution, which is good advice to give and hard advice to take: *only switch when there's
a clear and immediate business need.* For a product still looking for traction, the answer is no.

---

## The trade that never goes away: latency vs throughput

This is the same trade you watched in the Lab 01 sweep, stated as a business decision.

- **Latency** — how fast one user gets their answer. Lower is a better product.
- **Throughput** — how many answers the whole service produces per second. Higher is a cheaper
  product, because fewer GPUs serve the same crowd.

From Chapter 0 you know *why* they fight: batching more users into one read of the weights raises
throughput and makes each user wait longer. It's one dial. Turning it toward "cheap" turns it away
from "fast."

**Online** work — chat, code completion, voice — has an impatient human waiting. Optimize latency.

**Offline** work — transcribing a back catalogue of podcasts, embedding a document corpus overnight,
preparing training data — has nobody waiting. Optimize throughput; per-request latency can be
awful and it costs you nothing.

The idea in this section I'd steal for your own architecture work: **the same model may deserve two
separate deployments.** Whisper powering live dictation and Whisper chewing through an archive are
the same weights configured as opposite machines. If both have volume, running them as one service
means both get a compromise neither wanted.

---

## Consumer vs business

- **Consumer** — cost-sensitive, spiky, sometimes viral. One launch can 50× your traffic overnight.
  Optimize for marginal cost and for the ability to scale fast; keep latency and uptime decent.
- **B2B** — better margins, steadier traffic, but it's in someone's revenue path. Optimize latency
  and uptime; cost is a real but secondary concern.

Either way, compliance can delete options from the menu before engineering starts: data
sovereignty (are the GPUs in a region you're allowed to send this data to?), user privacy, and
sector regulation. Worth checking early, because "we can't use that provider" changes the plan
more than any tuning decision will.

---

## The highest-leverage optimization is choosing the model

> "The most important decision in model performance optimization isn't the runtime engine or
> speculation algorithm, it's which model you choose to work with in the first place."

This follows directly from Chapter 0's arithmetic. Time per token is set by how many bytes of
weights must be read. A 3B model is a quarter the size of a 12B one, so it reads a quarter as much,
so it's about four times faster — before you optimize anything at all. **No technique in this book
buys you a 4× win.** Choosing a smaller model does, for free, on day one.

So: find or create the *smallest model that is still smart enough*. And prefer popular
architectures — inference engines support them unevenly, and an unusual architecture quietly
removes half your optimization toolbox before you've started.

Three ways to get a small model to be smart enough:

**Evaluations ("evals")** — measuring how well a model does *your specific job*, not how it scores
on public benchmarks. Public benchmarks are saturated and gamed; labs are heavily incentivized to
top them. Goodhart's Law — when a measure becomes a target, it stops being a good measure.

Evals do two jobs, and the second is the one that matters for you: **they're your safety net for
optimization.** Quantization and speculation can damage output quality. Without a baseline
measurement you cannot tell whether the change you shipped made things 3× faster and slightly
dumber, which is often fine, or 3× faster and unusably dumber, which is not. **Build the eval
before you optimize, not after.** Same reflex as writing the test before the refactor.

**Fine-tuning** — take a pre-trained model and train it further on your own data. Same architecture,
same size, adjusted weights. The famous case is turning English into SQL: general coding models do
it well but weigh hundreds of billions of parameters, while SQL is a small, constrained language —
so a few-billion-parameter fine-tune can match them *on that one task*. That's an extreme example,
but the shape is common: a narrow domain, clear evals, and good labelled data buys you a much
smaller model.

**Distillation** — train a small "student" model to imitate a big "teacher." Different from
fine-tuning on the teacher's outputs: the student is shown the teacher's *probability
distributions* — not just the answer, but how confident it was across all possible answers, which
carries far more information per example. Rarer in practice. When a lab ships a family of sizes,
the small ones are usually trained independently rather than distilled, so the big model's quirks
don't get baked into them. DeepSeek-R1 is the well-known exception: at 671 billion parameters it
was too big for most people to run, so they also released versions distilled onto Llama 3 and
Qwen 2.5 — and note *why* that worked. Those architectures already had mature performance tooling.

---

## The metrics, and what they're really measuring

This is the section Lab 01 makes physical. From Chapter 0 you already know the mechanism, so these
should now read as consequences rather than definitions:

| Metric | What the user experiences | What it's measuring underneath |
|---|---|---|
| **TTFT** — time to first token | The wait before anything appears | **Prefill.** Compute-bound. Grows with prompt length. |
| **Perceived TPS** — tokens/sec/user | How fast the text scrolls | **Decode.** Memory-bandwidth-bound. Barely affected by prompt length. |
| **Total TPS** | Nothing — it's not a user metric | Whole-service output. A **throughput** number. |
| **ITL** — inter-token latency | The gap between words appearing | Same as perceived TPS, inverted. 10 ms ITL = 100 TPS. |

Two traps:

**"TPS" is ambiguous and people exploit it.** Perceived TPS (one user, a latency number) and total
TPS (the whole service, a throughput number) are different figures that move in *opposite*
directions when batch size changes. You watched this in the sweep: perceived TPS halved while total
TPS quadrupled. When a vendor advertises "250 tokens/sec," the first question is *whose*.

**TTFT and TPS only mean something when a human is reading the stream.** For an agent making a tool
call, no individual token is useful — the caller needs the complete result before doing anything.
Measure total response time instead. Optimizing TTFT for a workload nobody is watching is effort
spent on a metric with no consumer.

### Why the average lies

Response times are **right-skewed**: most cluster tightly around a typical value, with a long tail
of stragglers. The average sits above the middle and hides the tail completely.

Kiely: *"It's not good enough for most interactions to feel snappy if one in every ten takes
several seconds."*

So measure percentiles:

- **P50** — the median. Half of requests are slower.
- **P90** — 1 request in 10 is slower.
- **P95** — 1 in 20.
- **P99** — 1 in 100.

In my smoke run of the lab: mean TTFT 271 ms, P50 110 ms, P99 1,724 ms. Three numbers describing
one distribution, and the average is closer to a fiction than either of the others. A user hitting
the P99 waits sixteen times longer than the typical user — and if you'd written your SLO against
the mean, your dashboard would show no problem at all.

Good performance work drives the **P90 and P99** down. The tail is where trust is lost.

*(One inference-specific cause of that tail, worth knowing now: your request shares a batch with
strangers. Someone else's enormous prompt can slow your tokens down. It's a noisy-neighbour
problem operating at millisecond resolution, and it's a big part of why dedicated deployments beat
shared APIs on consistency.)*

### Inference time vs end-to-end time

- **Inference time** — the on-GPU work. Tells you whether your *optimization* is working.
- **End-to-end** — inference plus network, queueing, and your own application code. What the user
  actually feels.

The diagnostic rule, which will save you weeks:

> **Fast inference but slow end-to-end → the problem is your infrastructure, not your model.**

No amount of quantization fixes a queue. Measure both, always, or you'll spend a fortnight tuning
kernels to shave 20 ms off a request that's losing 400 ms to a load balancer in the wrong region.

---

## The bit the chapter leaves implicit: speed and cost are one dial

Chapter 1 treats latency budget and unit economics as two separate questions. Underneath, they're
the same question, and it's worth making that explicit now because it recurs in every later chapter.

You rent GPUs by the hour. Your cost per request is therefore *GPU-seconds per request*. GPU-seconds
per request is set by how many requests you can serve simultaneously in one read of the weights —
your batch size. And batch size is exactly the dial that trades latency against throughput.

So: **turning the dial toward "cheaper" turns it toward "slower," and vice versa.** They are not
two constraints to satisfy independently. They're one constraint with two names, and where you set
it is a product decision.

That reframing is why Chapter 1 exists before Chapter 2. You can't pick a point on that dial
without knowing what the product needs.

---

## Words you just met

- **Shared inference** — pay-per-token public API. No overhead, no control.
- **Dedicated deployment** — your own GPUs, pay per hour. Total control, real engineering, cold starts.
- **Eval** — a measurement of model quality on *your* task. Your baseline before optimizing.
- **Fine-tuning** — further training on your own data. Same size, better at your domain.
- **Distillation** — training a small model to imitate a big one's probability distributions.
- **P99** — the latency 1 request in 100 exceeds. Where trust is won or lost.
- **Right-skewed** — most values bunched low, a long tail high. Makes the mean misleading.

---

## Check yourself

1. Why can't you make a service both maximally cheap and maximally fast? Name the single dial.
2. Your mean TTFT is 200 ms and your P99 is 3,000 ms. What's happening, and roughly what fraction
   of users are affected?
3. Your on-GPU inference time is 80 ms and your users report 900 ms. Where do you look, and where
   do you definitely *not* waste your time?

---

## Your measurement

Fill in after Lab 01:

- Endpoint tested: ______
- P50 TTFT ____ ms · P95 ____ ms · P99 ____ ms
- Mean TTFT ____ ms → **mean ÷ P50 = ____×** *(the skew, in your own data)*
- Perceived TPS (P50): ____
- If the product required "first token within 500 ms," what **percentage** of your requests met
  it? ____ % *(not the average — the percentage. This is the number a product owner actually
  needs, and almost nobody reports it.)*
