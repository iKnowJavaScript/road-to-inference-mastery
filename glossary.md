# Glossary

Appendix A of the book has the canonical list. This file is different: terms go in here **in your
own words**, the day you actually meet one, with the moment you understood it.

Format: term — your definition — where you hit it.

---

**TTFT (time to first token)** — how long before the user sees anything. Set by *prefill*, which is
compute-bound. — Ch 1.4, measured in Lab 01.

**Perceived TPS** — tokens/sec/user after the first token. A *latency* metric. Set by *decode*,
which is bandwidth-bound. — Ch 1.4.

**Total TPS** — tokens/sec across the whole service. A *throughput* metric. Moves in the opposite
direction to perceived TPS when you change batch size. — Ch 1.4, seen in the Lab 01 sweep.

**ITL (inter-token latency)** — gap between tokens. 10ms ITL == 100 TPS. Inverse of perceived TPS.
— Ch 1.4.

**Prefill** — processing the whole input prompt in one pass. Compute-bound. Determines TTFT. — Ch 0.

**Decode** — generating output tokens one at a time. Memory-bandwidth-bound. Determines TPS. — Ch 0.

**Shared inference** — public API endpoint, pay per token. Zero overhead, no control. — Ch 1.1.

**Dedicated deployment** — your own GPUs, pay per hour. Full control, real engineering surface,
cold starts. — Ch 1.1.
