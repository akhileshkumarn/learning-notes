# Revision 2: inference speed problems and quiz

Problems and questions to answer from memory, each followed by the worked answer.
Note: [10: prefill, decode, KV cache and the memory limit](../notes/10-inference-prefill-decode-kv-cache-memory.md) ·
Code: [`code/04-inference-speed-model.py`](../code/04-inference-speed-model.py)

## Key points

1. **Decode ceiling = 1 ÷ T_load** = B ÷ bytes per token. A shorter load time means **more** tokens per second.
2. 4-bit **weights** don't make the **KV cache** 4-bit. The cache has its own format (often 16-bit).
3. A faster-math chip shrinks **T_math** only. With shared memory, **T_load** stays the same.
4. Keep units in bytes, operations and seconds; convert to ms at the end.

## Formulas

| What | Formula |
|---|---|
| Weight size | P · b |
| KV per token | 2 · L · d_kv · bytes per number |
| Load time | T_load = bytes loaded ÷ B |
| Math time | T_math = 2P · n ÷ F |
| Pass time | T = max(T_load, T_math) |
| Speed | n ÷ T |
| Decode ceiling | B ÷ bytes loaded per token |
| Flip point | n = F · b ÷ 2B |

---

## Problems: one model on an 8 GB Mac

P = 4 × 10⁹ parameters. 8 GB of memory, 3 GB used by the system and apps. 1 GB = 10⁹ bytes.
Ignore the KV cache until problem 5. All numbers are made up.

### P1: size

Weight size for 16-bit and 4-bit. Which fits in the 5 GB left?

**Answer:**

- 16-bit: 4 × 10⁹ × 2 = **8 GB** → doesn't fit
- 4-bit: 4 × 10⁹ × 0.5 = **2 GB** → fits (real files are a bit bigger, ~2–2.5 GB, because some parts stay 16-bit)

### P2: add bandwidth B = 40 GB/s

T_load and the decode ceiling for both. How many times higher is the 4-bit ceiling?

**Answer:**

| | T_load | Ceiling = 1 ÷ T_load |
|---|---|---|
| 16-bit | 8 ÷ 40 = 0.2 s | **5 tok/s** |
| 4-bit | 2 ÷ 40 = 0.05 s | **20 tok/s** |

**4×** higher: ¼ the bytes to load.

### P3: add CPU math speed F = 800 × 10⁹ ops/s

4-bit, 200-token prompt. Prefill and decode speed, which bound, and the flip point.

**Answer:** 2P = 8 × 10⁹ operations per token; ÷ 800 × 10⁹ = **10 ms** per token.

| | T_load | T_math | T | Speed | Bound |
|---|---|---|---|---|---|
| Prefill (n = 200) | 50 ms | 200 × 10 = 2 s | 2 s | **100 tok/s** | compute |
| Decode (n = 1) | 50 ms | 10 ms | 50 ms | **20 tok/s** | memory |

Flip point = 800 × 10⁹ × 0.5 ÷ (2 × 40 × 10⁹) = **5**. Prefill (200) is above it, decode (1) below ✓.
Decode is at exactly the 4-bit ceiling from P2, because it's memory-bound.

### P4: add an NPU, F = 3 × 800 × 10⁹ = 2,400 × 10⁹, same memory

Both speeds again. How many times faster, and why? New flip point?

**Answer:** math per token = 8 × 10⁹ ÷ 2,400 × 10⁹ = **3.33 ms**. T_load is unchanged: 50 ms.

| | T_load | T_math | T | Speed | vs CPU |
|---|---|---|---|---|---|
| Prefill (n = 200) | 50 ms | 667 ms | 667 ms | **300 tok/s** | **3×** |
| Decode (n = 1) | 50 ms | 3.33 ms | 50 ms | **20 tok/s** | **1×** |

Prefill was waiting on math, and the NPU made T_math 3× smaller. Decode was waiting on memory, and the NPU
didn't change T_load, because the memory (B) is shared.

Flip point = 2,400 × 10⁹ × 0.5 ÷ (80 × 10⁹) = **15** (up from 5). A faster-math chip needs even more
tokens per pass before math becomes the limit, so decode (n = 1) stays memory-bound.

### P5: add a KV cache: L = 25, d_kv = 500, 2 bytes per number

4-bit weights, CPU. Cache after 10,000 tokens? Still fits? New decode speed?

**Answer:**

1. KV per token = 2 × 25 × 500 × **2** = **50,000 bytes**. The cache is 16-bit even though the weights are 4-bit.
2. After 10,000 tokens: 50,000 × 10,000 = 5 × 10⁸ bytes = **0.5 GB**
3. Weights + cache = 2 + 0.5 = **2.5 GB ≤ 5 GB** → fits
4. Decode: T_load = 2.5 ÷ 40 = **62.5 ms**, T_math = 10 ms, T = 62.5 ms → **16 tok/s**, still memory-bound,
   **slower** than 20 tok/s without the cache.

---

## Quiz

### Q1: what are prefill and decode, and why can only one process many tokens together?

**Answer:** prefill processes the whole prompt together and produces the first output token; decode produces
the rest one token at a time. Prompt tokens all exist already, so they go through each layer as one table and
the weights are loaded once for all of them. Output tokens don't exist yet: each one needs the previous one.

### Q2: "This NPU does math 10× faster, so replies will appear 10× faster." What's wrong?

**Answer:** decode waits on T_load, and the NPU only shrinks T_math. T_load = Pb ÷ B doesn't change, because
the NPU shares the same memory. A reply is mostly decode, so only the wait for the first token gets much shorter.
P4: 3× faster math gave prefill 3× and decode 1×.

### Q3: what does 4-bit change in the formulas, and what doesn't it change? What does it cost?

**Answer:** b goes from 2 to 0.5, so T_load drops to ¼; the 2P operations don't change. Decode (memory-bound)
gets up to 4× faster; prefill (compute-bound) barely changes. The cost is accuracy: each weight is rounded to
one of only 16 levels, so the model predicts text a little worse. My Qwen2.5-0.5B's perplexity went from
16.52 to 18.18 (higher = worse).

### Q4: true or false: "The KV cache makes the model smaller."

**Answer:** false. The weights stay the same size. The cache is **extra** memory on top of them, and it grows
with every token. It saves computing, not memory.
