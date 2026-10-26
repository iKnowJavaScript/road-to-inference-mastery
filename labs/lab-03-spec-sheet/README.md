# Lab 03 — Spec sheet teardown

**Chapter:** 3 · **GPU required:** no · **Cost:** $0 · **Time:** 60–75 min

Chapter 3 is a catalogue. This turns it into the only number that decides a purchase:
**cost per million tokens.**

```bash
cd labs/lab-03-spec-sheet
node tco.mjs --model Qwen/Qwen3-8B --bits 8 --batch 32
```

| File | What it is |
|---|---|
| `gpus.json` | Specs. **Dense** TFLOPS at each precision, bandwidth, VRAM, NVLink, MIG. Verifying this is assignment 1. |
| `prices.json` | On-demand $/GPU-hour. **These rot.** Dated and sourced. Re-checking is assignment 2. |
| `tco.mjs` | Cross-references both against a real model's `config.json` from Hugging Face and ranks by $/M tokens. |

Flags: `--model` (required), `--bits 16|8|4`, `--batch N`, `--sweep-batch 1,8,32,...`, `--seq N`.

## What a run looks like

```
Qwen/Qwen3-8B · batch 32 · fp8

GPU                  GPUs     $/hr     tok/s   $/M tok    bound  sat.batch
H100 SXM5 80GB          1    $2.90     13088    $0.062   memory        296  ← cheapest
B200 192GB              1    $8.79     31256    $0.078   memory        282
H200 SXM 141GB          1    $5.29     18754    $0.078   memory        207
L40S 48GB               1    $0.97      3376    $0.080   memory        210
H100 PCIe 80GB          1    $2.50      7814    $0.089   memory        189

excluded: A100 (no fp8 Tensor Cores)
```

Read the two rightmost columns together with the first. **The B200 is 2.4× faster than the H100 and
26% more expensive per token.** That's the whole lesson of the lab in one row: tokens per second
sells GPUs, cost per token buys them.

## Assignments

**1. Verify `gpus.json` against the vendor spec sheets.** Every row. For each, confirm you're reading
the **dense** figure and note which precision. Two deliberate frictions are in there to catch:

- The book quotes the B200 at "~5 petaFLOPS" FP8; spec sheets say 4.5. Reconcile it, decide which to
  trust, and write down why.
- `h100_pcie` is listed separately from `h100_sxm` on purpose. Providers advertise both as "H100."
  Work out what the cheaper one actually costs you in bandwidth.

**2. Fix `prices.json`.** The prices in there are from one aggregator on one day. Replace them with
prices from providers you can actually create an account on and pay from where you are — that
constraint is real and it belongs in the table. Add AWS `p5`/`g6e` on-demand so the hyperscaler
premium is visible next to the neoclouds.

**3. Find the bandwidth price line.** Since decode is memory bound, $/M tokens is essentially
`price ÷ bandwidth`. Compute that for every GPU:

```
H100 SXM    $0.87 per TB/s-hour
H200        $1.10
B200        $1.10
L40S        $1.12
H100 PCIe   $1.25
A100        $0.52
```

The market has converged on roughly **$1.10 per TB/s-hour**. Two rows are off that line — explain
each. (One is a genuine bargain. The other is a trap; assignment 4 is why.)

**4. The A100 paradox.** The A100 is the cheapest bandwidth on the market by a wide margin — and it
has no FP8 Tensor Cores. Run `--bits 16` and compare the A100 against the H100 at `--bits 8`.
Half the price per TB/s, twice the bytes to move. Who wins, and by how much? This is the clearest
case in the book of a hardware decision and a precision decision being the same decision.

**5. The batch-size cliff, priced.** `--sweep-batch 1,8,32,128,296,512`. Watch `bound` flip and watch
$/M tokens fall. Then answer: at batch 1, what are you paying per million tokens, and what fraction
of the GPU are you actually using?

**6. The multi-GPU trap.** Run a model too big for one GPU:

```bash
node tco.mjs --model Qwen/Qwen3-235B-A22B --bits 8 --batch 64
```

Note that the MoE needs **all 235B** resident in VRAM even though only 22B is read per token — so
capacity is set by total parameters and speed by active ones. Then look at the L40S row and the
`NO NVLINK` flag. The tool's multi-GPU scaling is optimistic-linear; say in one sentence why the
L40S number is the most wrong number in the table.

**7. Make the H200 prediction, then bet on it.** H100 and H200 have identical FLOPS. Before running
anything, write down your predicted effect on TTFT, on tokens/sec, and on saturation batch size.
Then check against the tool. **Keep this written down** — Week 3 is where you find out whether real
hardware agrees with you.

## What to write up

**"The fastest GPU is rarely the cheapest."** Lead with the table. The B200 being 2.4× faster and
26% dearer per token is the hook, and the $1.10-per-TB/s-hour line is the insight — it says the
market prices GPUs by bandwidth, which is exactly what Chapter 2 predicts it should do for a
memory-bound workload.

## Caveats, which are the point

- **Multi-GPU scaling here is optimistic-linear.** Real tensor parallelism pays the interconnect.
  Without NVLink it pays a lot more.
- **This is a ceiling, not a benchmark.** No real deployment reaches it.
- **Prices are a snapshot.** By the time you read this they're wrong.

Week 3 is where you rent one of these and find out how far off all three of those make you.
