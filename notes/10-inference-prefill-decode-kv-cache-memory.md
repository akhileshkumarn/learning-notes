# LLM inference: prefill, decode, KV cache and the memory limit

Previous: [ML basics: where the gradient formula comes from](09-ml-basics-gradient-from-first-principles.md).
Code: [`code/04-inference-speed-model.py`](../code/04-inference-speed-model.py).

The question behind this note: why can't a good open model just run fast on an 8 GB laptop, and what does
faster hardware actually fix?

**Inference** means running a model that is already trained, to produce text.

---

## 1. Tokens, one at a time

A **token** is a piece of text (often a word or part of a word). Each token becomes a list of numbers, its
**embedding**. The model takes all the tokens so far and predicts **one** next token. That token is added to
the text and the model runs again.

| Tokens so far | Next token |
|---|---|
| The sky | is |
| The sky is | blue |
| The sky is blue | . |

---

## 2. Prefill and decode

| Phase | What it does |
|---|---|
| **Prefill** | Process the whole prompt and produce the first output token |
| **Decode** | Produce every later output token, one at a time |

### What happens inside a layer

My Qwen2.5-0.5B (from its config file): each token's list has **896** numbers, and there are **24** layers.

A layer with 896 nodes, each with 896 weights, has 896 × 896 weights. That count **doesn't depend on how many
tokens there are**. A token is not a node: each token is one input that goes through all the nodes.

Like training on several examples with the same w, every token uses the **same** weights.

Tiny example: 1 node with weights [1, 2], 3 tokens.

| Token | Its numbers | Output = 1×a + 2×b |
|---|---|---|
| The | [3, 1] | 5 |
| sky | [0, 2] | 4 |
| is | [1, 1] | 3 |

The weights were loaded **once** and used 3 times. In practice the 100 prompt tokens are stacked as a table
of 100 rows × 896 numbers, and the whole table goes through layer 1, then layer 2, and so on.

### Why prompt tokens can go together

They are all known at the start, so there's nothing to wait for. The weights are fetched from memory **once**
and used on all 100 rows.

The model gives a guess for the next token at **every** position, but the guesses at positions 1–99 are
thrown away (those tokens are already known). Only the guess at position 100 is used: it's the first output
token. Tokens 1–99 are processed so that token 100 can **look back** at them (attention).

(In training, the guesses at every position are used, because each can be checked against the real next token.)

### Why output tokens can't

To compute what follows "blue", "blue" must already exist. Each new token needs its own trip through every
layer. During decode the table has just **1 row**, but all the weights still have to be loaded. They are
reloaded because the chip's fast on-chip memory is far too small to hold the whole model.

### Correction to the layer picture

- After the weighted sum there's an **activation** (like ReLU).
- The last of the 24 layers still gives 896 numbers. One final layer turns them into a **score for every
  token in the vocabulary** (151,936 for Qwen), and the highest is picked.
- A real LLM "layer" is a block: **attention** (where tokens look back at earlier tokens, the only place
  they affect each other) + a small network that treats each token on its own.

**Trust gap:** how attention works is taken on trust here.

---

## 3. KV cache

For attention, each token leaves behind two lists of numbers in each layer: a **key (K)** and a **value (V)**.

**Trust gap:** how K and V are computed and used is attention math, for a later note.

**Why they never change:** a token only looks **back**, never forward. Token 1's K and V depend only on
token 1, token 2's only on tokens 1–2, and so on. Adding "blue" later can't change any earlier token's K or V.
So they can be stored and reused. That store is the **KV cache**.

### What it saves

100-token prompt and a 100-token reply.

**Without a cache**, each step feeds the whole text so far back in:

| Step | Text fed in | Tokens fed in | Produces |
|---|---|---|---|
| 1 | prompt | 100 | output 1 |
| 2 | prompt + output 1 | 101 | output 2 |
| … | … | … | … |
| 100 | prompt + outputs 1–99 | 199 | output 100 |

Sum 100 + 101 + … + 199: there are 100 numbers. Pair them outside-in: 100 + 199 = 299, 101 + 198 = 299, …
100 numbers make 50 pairs, so the sum is 50 × 299 = **14,950**.
(Check the trick: 3 + 4 + 5 + 6 = 18 directly, and (3 + 6) + (4 + 5) = 2 × 9 = 18 ✓.)

**With a cache**, every token that goes through the layers has its K and V stored, whether it came from the
prompt or was generated. Once stored, it's never processed again.

| Step | Fed through the layers | Only read from the cache | Produces |
|---|---|---|---|
| prefill | tokens 1–100 (together) | nothing | token 101 |
| 2 | token 101 | 1–100 | token 102 |
| 3 | token 102 | 1–101 | token 103 |
| … | … | … | … |
| 100 | token 199 | 1–198 | token 200 |

Total = 100 + 99 × 1 = **199**.

| What gets reprocessed | Total token-processings |
|---|---|
| Nothing cached: everything, every step | 14,950 |
| Only the prompt cached | 100 + (1 + 2 + … + 99) = 100 + 4,950 = 5,050 |
| Everything cached (the real KV cache) | **199** |

### What it costs

Per token, 1 K list + 1 V list in every layer:

$$\text{KV bytes per token} = 2 \cdot L \cdot d_{kv} \cdot (\text{bytes per number})$$

Qwen2.5-0.5B (config: 24 layers, 2 key/value heads of 64 numbers = 128 numbers per list, 16-bit):

2 × 24 × 128 × 2 = **12,288 bytes ≈ 12 KB per token**

At its maximum context of 32,768 tokens: 12,288 × 32,768 ≈ **0.4 GB**, about 40% on top of its 1 GB of weights.

**Trust gap:** why the K/V list is 128 numbers and not 896 is an attention detail.

Two consequences:

1. Memory grows with the conversation.
2. Every decode step reads **all the weights + the whole cache**.

The KV cache doesn't make the model smaller. It's **extra** memory on top of the weights.

### In short

- It **stores** K and V, for every token, in every layer.
- It **saves** redoing the math for all the old tokens on every run.
- It **costs** RAM space, growing with every token, and more bytes to carry on every decode run.

**Why does a long chat get slower? Is it because the RAM is filling up?** No. The new token looks back at every
earlier token, so each decode run carries the whole cache to the chip along with the weights. More bytes per
run means a longer T_load. Filling the RAM is a separate problem: whether everything fits at all.

---

## 4. The speed limits, derived

### Symbols

| Symbol | Meaning | Where I get it |
|---|---|---|
| P | parameters | model card ("1.5B" = 1.5 × 10⁹) |
| b | bytes per parameter | 8 bits = 1 byte, so 16-bit → 2, 4-bit → 0.5 |
| L | layers | config file |
| d_kv | numbers per K or V list | config file |
| B | memory bandwidth (bytes/s) | spec sheet, or measure |
| F | math speed (operations/s) | spec sheet (peak), or time a big matrix multiply |
| n | tokens going through together | prefill: prompt length; decode: 1 |

### Load time

The weights are P × b bytes, and memory delivers B bytes per second:

$$T_{\text{load}} = \frac{P \cdot b}{B}$$

There's **no n**: the weights load once per pass, whether 1 or 100 tokens use them.

**Are the weights loaded once, or again for every token?** There are two different moves:

| Move | How often |
|---|---|
| Disk → RAM | once, when the model is opened |
| RAM → chip | **again on every run** |

T_load is the second one. A **run** is one full pass through all the layers. The chip's own storage is far
smaller than the model, so each layer's weights are used and then overwritten by the next layer's. Prefill is
one run. Every decoded token is another run, so 100 output tokens carry all the weights about 100 times.

**Prefill depends on n, so why doesn't T_load?** All the tokens in a run use the same weights: layer 1 arrives
once, all 100 tokens are multiplied with it, and only then does layer 2 replace it. That's one carry and 100
tokens' worth of math. So n appears in T_math, not in T_load.

### Math time

One node with 896 inputs: y = w₁x₁ + … + w₈₉₆x₈₉₆ is 896 multiplications + 895 additions ≈ **2 operations
per weight**. Every weight is used once per token, so one token takes **2P operations**. n tokens take 2P·n.
Time = operations ÷ (operations per second):

$$T_{\text{math}} = \frac{2P \cdot n}{F}$$

In words: how long the chip takes to do all the multiplications and additions of one run, if the weights were
already there.

**n is the tokens in one run, not the tokens I want generated.** In decode n stays 1 however long the reply is.
A longer reply means more runs, not a bigger n.

**Trust gap:** attention adds a little math beyond 2P. It's small unless the text is very long.

### What F is

$$F = \text{cores} \times \text{clock speed} \times \text{operations per core per tick}$$

- **Tick:** the chip's clock beats like a metronome, and each part of the chip takes one step per tick.
  3 GHz = 3 × 10⁹ ticks per second. (Ticks are time, bits are data.)
- **Operations per tick:** a wide core holds, say, 8 numbers side by side and multiplies 8 pairs with one
  instruction. Many chips also multiply and add in one step (a × b + c = 2 operations).
  Example: 3 GHz × 8 × 2 = 48 billion ops/s per core; 8 cores → 384 billion.
- F is set **inside the chip**. It doesn't depend on RAM (that's B).
- **On a spec sheet** it's called compute throughput, in **FLOPS** (floating-point operations per second) or
  **TOPS** (trillion operations per second, common for NPUs). These are peak values.

**Measured on my M1 CPU:** multiply two 2048 × 2048 tables of 32-bit numbers (= 2048 tokens × a 2048-node layer).
There are 2048 × 2048 outputs, each a sum of 2048 products ≈ 2 × 2048 operations, so 2 × 2048³ ≈ 17.2 billion
operations. Fastest of 5 runs: 19.4 ms. F ≈ 17.2 × 10⁹ ÷ 0.0194 ≈ **885 × 10⁹ ops/s**.

**Trust gaps:** this is higher than 8 plain cores would give, possibly because numpy uses a matrix unit
inside the M1 (not checked). It measures a big table (n = 2048). With n = 1, real speed is lower.

### The slower one wins

Loading and math happen at the same time (the next layer's weights arrive while the current one is computed):

$$T = \max(T_{\text{load}},\ T_{\text{math}}) \qquad \text{speed} = \frac{n}{T}$$

- T_load larger → **memory-bound**
- T_math larger → **compute-bound**

**Why the larger one, and not the sum?** Two different parts work at the same time: memory brings layer 2 while
the math units compute layer 1. Example with 4 layers, each 10 ms to carry and 2 ms to compute:

| Layer | Carrying | Math |
|---|---|---|
| 1 | 0–10 ms | 10–12 ms |
| 2 | 10–20 ms | 20–22 ms |
| 3 | 20–30 ms | 30–32 ms |
| 4 | 30–40 ms | 40–42 ms |

The sum would be 40 + 8 = 48 ms, but it finishes at 42 ms, close to max(40, 8) = 40. The extra 2 ms is the
last layer's math, a smaller share when there are more layers.

**What "bound" means:** limited by. To find the limit, compare the two **times** inside one run, not the prefill
and decode speeds. To test it, improve one part and see if the speed changes.
Example: P = 4 × 10⁹, 4-bit, B = 80 GB/s, F = 2 × 10¹² ops/s.

| | Prefill (n = 200) | Decode (n = 1) |
|---|---|---|
| Original | max(25, 800) ms → 250 tok/s | max(25, 4) ms → 40 tok/s |
| Memory 2× faster | max(12.5, 800) → 250, no change | max(12.5, 4) → 80, doubles |
| Math 2× faster | max(25, 400) → 500, doubles | max(25, 2) → 40, no change |

Prefill only improves with faster math, so it's compute-bound. Decode only improves with faster memory, so
it's memory-bound.

### Qwen2.5-0.5B, 16-bit, on my M1

P = 0.5 × 10⁹, b = 2, B ≈ 68 × 10⁹ (Apple's spec, not measured), F ≈ 885 × 10⁹ (measured).

- T_load = 10⁹ ÷ 68 × 10⁹ = **14.7 ms**
- math for one token = 10⁹ ÷ 885 × 10⁹ = **1.13 ms**

| | T_load | T_math | T | Speed | Bound |
|---|---|---|---|---|---|
| Prefill (n = 100) | 14.7 ms | 113 ms | 113 ms | 885 tok/s | compute |
| Decode (n = 1) | 14.7 ms | 1.13 ms | 14.7 ms | 68 tok/s | memory |

Same chip, same model: the bottleneck flips **only because of n**.

### Where it flips

$$\frac{2P \cdot n}{F} = \frac{P \cdot b}{B} \;\Rightarrow\; n = \frac{F \cdot b}{2B}$$

On my M1: 885 × 2 ÷ (2 × 68) ≈ **13**. Fewer than ~13 tokens per pass → memory-bound. Decode is always n = 1.

**Why does the limit change there?** Look at who is waiting. Example: 40 ms to carry, 2 ms of math per token.

| n | Math | Who waits | Speed |
|---|---|---|---|
| 1 | 2 ms | math waits 38 ms for weights | 25 tok/s |
| 10 | 20 ms | math waits 20 ms | 250 tok/s |
| 20 | 40 ms | nobody | 500 tok/s |
| 100 | 200 ms | weights wait for the math | 500 tok/s |

Below 20 the math units have empty time, so an extra token is free. Above 20 there's none left, so every extra
token adds 2 ms. The flip point is the number of tokens whose math exactly fills the carrying time: 40 ÷ 2 = 20.

### The decode ceiling

With n = 1, T can't be less than T_load:

$$\text{decode speed} \le \frac{B}{\text{bytes per token}} = \frac{B}{P \cdot b + \text{KV cache bytes}}$$

Qwen at the full 32,768-token context: 68 ÷ (1 + 0.4) ≈ **48.5 tok/s**. Long conversations decode slower.

### What 4-bit changes

Only b changes, 2 → 0.5. The number of operations stays the same.

So T_load drops to a quarter and T_math doesn't move. **Prefill is limited by math, and 4-bit doesn't change the
number of operations**, so prefill gains nothing. Decode is limited by carrying, so it gains up to 4×.

- My M1: T_load = 3.68 ms, T_math = 1.13 ms → still memory-bound → **272 tok/s**, the full 4×.
- A weaker chip (F = 100 × 10⁹, made up): math per token = 10 ms.

| | T_load | T_math | T | Decode speed |
|---|---|---|---|---|
| 16-bit | 14.7 ms | 10 ms | 14.7 ms | 68 tok/s |
| 4-bit | 3.68 ms | 10 ms | 10 ms | 100 tok/s |

Only **1.47×**, because math became the slower part. 4-bit helps decode most when it's memory-bound.
The cost is accuracy: my Qwen's perplexity went from 16.52 to 18.18 with 4-bit GPTQ.

**Trust gaps:** loading and math never overlap perfectly, and 4-bit numbers need unpacking before the math.
These numbers are **ceilings**.

---

## 5. CPU, GPU, NPU

The three mainly differ in **F**:

| Chip | Built like | F | Flexibility |
|---|---|---|---|
| CPU | A few powerful cores (M1: 8) | moderate | runs anything |
| GPU | Hundreds to thousands of simple lanes running the same instruction | high | anything that repeats the same math on many numbers |
| NPU | A fixed grid of multiply-add units, often on 8-bit numbers | very high for its size and power | only neural-network matrix math |

(Apple advertises the M1 Neural Engine at about 11 trillion operations per second: their claim, not measured.)

On phones and Macs, all three **share the same memory**, so **B stays the same** whichever chip runs the model.
(A desktop graphics card is different: it has its own faster memory.)

Moving from CPU to NPU raises F:

- T_math shrinks → **prefill** (compute-bound) speeds up by about the F ratio.
- T_load is unchanged → **decode** (memory-bound) barely changes.
- The flip point F·b ÷ 2B goes **up**, so decode stays memory-bound.

**Why might chatbot replies barely get faster with 10× the math speed?** A reply is mostly decode, and decode's
math was already finished early and waiting. T_math shrinks, but T_load is still the maximum.

Prefill's gain also has a limit. With 40 ms of carrying and 200 ms of math, 10× faster math takes 20 ms, but the
run still takes 40 ms: 5× faster, not 10×. Speeding up a part only helps while it's the slower part.

---

## 6. The method

1. **Weight size** = P · b
2. **KV cache** = 2 · L · d_kv · bytes per number × tokens so far
3. **Fits?** weights + cache ≤ memory left after the system and apps
4. **T_load** = bytes loaded ÷ B (bytes = P·b, plus the cache in decode)
5. **T_math** = 2P · n ÷ F
6. **T** = max(T_load, T_math): memory-bound or compute-bound
7. **Speed** = n ÷ T
8. **Flip point** n = F·b ÷ 2B
9. **Total reply time** = T_prefill + (output tokens − 1) × T_decode (prefill gives the 1st output)
10. **Quantization:** change b and repeat. Only T_load changes.

### Words to use

Both times are work ÷ speed. The proper names:

| Everyday word | Carrying (T_load) | Math (T_math) |
|---|---|---|
| work, "distance" | **bytes moved per run** (data movement) | **number of operations** (compute work) |
| speed | **memory bandwidth** (B) | **compute throughput** (F) |

Example: "4-bit cuts the weight bytes moved per token to a quarter, so memory-bound decode can run up to 4× faster."

## 7. Worked problem

**Machine:** 8 GB, 3 GB used by the system. B = 60 GB/s, F = 600 × 10⁹ ops/s.
**Model:** P = 1.5 × 10⁹, L = 28, d_kv = 256, cache in 16-bit.
**Task:** 200-token prompt, 300-token reply. Made-up numbers, 1 GB = 10⁹ bytes.

### 16-bit (b = 2)

1. Size = 1.5 × 10⁹ × 2 = **3 GB**
2. KV per token = 2 × 28 × 256 × 2 = **28,672 bytes**; at 500 tokens ≈ **0.014 GB**
3. 3.01 GB ≤ 5 GB → **fits**
4. T_load = 3 ÷ 60 = **50 ms**
5. 2P = 3 × 10⁹ operations per token; ÷ 600 × 10⁹ = **5 ms** per token
6. Prefill (n = 200): max(50, 1000) = **1 s** → compute-bound. Decode (n = 1): max(50, 5) = **50 ms** → memory-bound
7. Prefill **200 tok/s**, decode **20 tok/s** (19.9 with the full cache)
8. Flip point = 600 × 2 ÷ (2 × 60) = **10**
9. Total = 1 + 299 × 0.05 = **15.95 s**

### 4-bit (b = 0.5)

1. Size = **0.75 GB**
4. T_load = 0.75 ÷ 60 = **12.5 ms**
5. Math unchanged: **5 ms** per token
6. Prefill: max(12.5, 1000) = 1 s → **200 tok/s, no faster**. Decode: max(12.5, 5) = 12.5 ms → **80 tok/s, 4× faster**
8. Flip point = 600 × 0.5 ÷ 120 = **2.5**
9. Total = 1 + 299 × 0.0125 = **4.74 s**

### What it shows

1. Prefill is limited by math, decode by memory. The only difference is n.
2. 4-bit made decode 4× faster and prefill no faster.
3. For a long reply, decode dominates: 14.95 of the 15.95 s.
4. The KV cache matters only for long texts.

### Also: CPU vs NPU

1B parameters, 16-bit, B = 50 GB/s, prompt n = 100. CPU F = 100 × 10⁹, NPU F = 400 × 10⁹.
T_load = 40 ms for both (shared memory). Math per token: CPU 20 ms, NPU 5 ms.

| | T_load | T_math | T | Speed |
|---|---|---|---|---|
| CPU prefill | 40 ms | 2000 ms | 2000 ms | 50 tok/s |
| NPU prefill | 40 ms | 500 ms | 500 ms | 200 tok/s (4×) |
| CPU decode | 40 ms | 20 ms | 40 ms | 25 tok/s |
| NPU decode | 40 ms | 5 ms | 40 ms | 25 tok/s (1×) |

4× faster math: prefill 4×, decode nothing.

---

Problems and quiz for this note: [revision 2](../revision/02-inference-speed-problems-and-quiz.md).
