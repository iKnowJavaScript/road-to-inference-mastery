# Start here

**You only need this one file.** It gets rewritten each week. Everything else opens when this says so.

---

## Week 2, second half — Ch 3 (Hardware) done, now the lab

| Open it | When | What it is |
|---|---|---|
| **`notes/ch03-hardware.md`** | now | The chapter plus three things it leaves implicit — the H200 as a pure roofline experiment, a units trap that makes InfiniBand look 8× better than it is, and why Rubin's CPX matters |
| **`labs/lab-03-spec-sheet/README.md`** | after the note | Turns the spec sheet into cost per million tokens |
| `notes/ch02-models.md` | if the measurement box is still blank | Lab 02's ceiling goes in there |
| `glossary.md` | any time a word won't stick | Add your own |

### 1 · Read `notes/ch03-hardware.md` — *30 min*

Shorter than the Ch 2 note, because the chapter is mostly catalogue. The parts that aren't:

- **The H200 has identical compute to the H100.** Only bandwidth and capacity change. So you can
  predict its entire effect from Chapter 2 without benchmarking anything: decode +43%, prefill +0%,
  and the batch needed to saturate drops from 296 to 206.
- **NVLink is quoted in gigaBYTES, InfiniBand in gigaBITS.** Convert and the gap is 18×, not 2.25×.
  That one unit change is why the 8-GPU node boundary is such a big deal.
- **Rubin ships a separate chip for prefill.** Chapter 5 teaches disaggregation as software. NVIDIA
  is etching it into silicon.

### 2 · Lab 03 — tokens per dollar — *60–75 min*

```bash
cd labs/lab-03-spec-sheet
node tco.mjs --model Qwen/Qwen3-8B --bits 8 --batch 32
```

The headline: **the B200 is 2.4× faster than the H100 and 26% more expensive per token.** Tokens per
second sells GPUs; cost per token buys them.

Assignments 3, 4 and 7 are the ones I'd not skip:

- **3** finds the price of bandwidth (~$1.10 per TB/s-hour, with two rows off the line — one bargain,
  one trap).
- **4** is the A100 paradox: cheapest bandwidth on the market, no FP8, so twice the bytes. Hardware
  choice and precision choice turn out to be the same choice.
- **7** has you write down a prediction about the H200 *before* running the tool, and keep it. Week 3
  is where real hardware tells you whether you were right.

*Done when:* `prices.json` has prices from providers you can actually pay, and the measurement box
at the bottom of the Ch 3 note is filled in.

### 3 · Write a post — *45 min*

**"The fastest GPU is rarely the cheapest."** Lead with the Lab 03 table, land on the
$1.10-per-TB/s-hour line. That line is Chapter 2 showing up in market prices: for a memory-bound
workload, the market should price bandwidth, and it does.

---

## Then: Week 3, and it's the big one

Chapters 4 (Software) and 5 (Techniques), and the first time you rent a GPU. You'll deploy vLLM,
point your Lab 01 harness at it, and finally be able to separate *inference time* from *queue time* —
the ambiguity that made your Qwen3 run so confusing.

Say the word when you've read Chapter 4 and I'll write the note and Lab 04.

Before you spend anything, two things from Week 2 become your controls:

- Lab 02's ceiling for whatever model you deploy
- Lab 03's prediction for whichever GPU you rent

Measuring against a written-down prediction is worth several times more than measuring blind.

---

## Still open

- [ ] The `TODO` in `bench.mjs` — percentage-under-target TTFT. Your data made the case twice.
- [ ] A non-reasoning model baseline (the `gpt-4o-mini` run came back `n=0`)
- [ ] Posts: Week 1 ("TPS is not one number"), Week 2a ("The number that explains LLM serving is 295"),
      Week 2b ("The fastest GPU is rarely the cheapest"). Three drafts owed. They can be one post with
      three sections if that's what gets them published.

---

## Things worth knowing

**Read the chapter before my note, always.** The notes assume you've just read it and go past it.

**Don't look up unknown terms mid-chapter.** Kiely usually defines them a few pages later, and
Appendix A has all of them. Underline and move on.

**The labs are the course.** The reading is ~90 minutes a week. The understanding comes from the
terminal.

**Tell me when something is too dense, too thin, or uses a word I haven't been given.** That feedback
has improved every note so far.

---

## Where you are

- [x] **W1** · Ch 0–1 · Lab 01 — latency harness. Skew, per-metric sample size, the concurrency
      trade priced at 5.1×, and the reasoning-model TTFT bug.
- [x] **W2** · Ch 2–3 · Lab 02 done, Lab 03 ready — roofline, batch-296, FlashAttention's 33× swing
- [ ] **W3** · Ch 4–5 · Labs 04–05 — **first GPU spend**
- [ ] **W4** · Ch 6–7 · Labs 06–07
- [ ] **W5** · Capstone

No dates. The order is what matters.
