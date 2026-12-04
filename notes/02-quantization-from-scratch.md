# Quantization from scratch: my revision notes

Built step by step from my own answers to questions. Read top to bottom.

---

## The question that started it all

**How can I run a big AI model on my Mac, which only has 8 GB of memory?**

Everything below is the answer to that question, one small step at a time.

---

## Words I learned (plain English)

| Word | What it means |
|---|---|
| **model** | The AI itself (for example Qwen2.5-0.5B). Inside, it is just a huge list of fixed numbers plus the steps that use them. |
| **weight** (also called **parameter**) | One fixed number inside the model. A model has millions or billions of them. |
| **0.5B / 8B** | How many weights the model has. 0.5B = 500 million weights. 8B = 8 billion. |
| **layer** | One step of the model. The model is one network made of many layers in a row. Each layer has its own weights. |
| **token** | A small piece of text (a word or part of a word). My prompt is split into tokens first. |
| **embedding** | The very first step: turning each token into a list of numbers. |
| **bit** | The smallest unit of storage: a single 0 or 1. |
| **byte** | 8 bits. |
| **16-bit weight** | A weight stored using 16 bits (2 bytes). The normal way. |
| **quantization** | Storing each weight with fewer bits, by rounding it, so the model takes less memory. |
| **4-bit model** | A model where each weight is stored in 4 bits (half a byte). |
| **rounding error** | How far a weight moved because of rounding (for example 0.4823 → 0.6 is off by about 0.12). |
| **scale** | The number we divide each weight by before rounding, and multiply back by afterwards. Like the **value of one ₹50 note**. **One scale is shared by a whole group** of weights. |
| **code** | The rounded whole number we actually save for **each weight** (for example 3, −1, 2). Like **how many notes**. |
| **group** | A small chunk of weights inside one layer (usually 128 weights). Each group gets its own scale. A group is **smaller** than a layer. |
| **size (of weights)** | How **big the weight numbers are** (0.09 is small, 5.0 is big). Not how many weights there are. |
| **outlier** | One weight much bigger than the others around it (like a 5.0 among 0.05s). |

> **The most important formula:** **weight ≈ code × scale**
> One scale is shared by a group; each weight has its own code.
> ₹ example: ₹137 with ₹50 notes → 137 ÷ 50 = 2.74 → round → **3 notes** (code) → back: 3 × ₹50 = ₹150.
> (I once mixed these up and thought the code was the number we divide by. It is the other way round: we divide by the **scale**, and the answer we save is the **code**.)

### How the pieces fit inside each other

```
model
 └── layers          (the steps the prompt passes through)
      └── groups     (a layer chopped into chunks of, say, 128 weights)
           └── weights   (each gets its own code; the group shares one scale)
```

(Earlier I used the word "part"; it just meant a layer. It's dropped now: use layer and group.)

---

## Step 1: How big is a model in memory?

A model is just numbers (the weights). So:

> **memory needed = number of weights × space for each weight**

Example: an 8B model with 2 bytes per weight needs 8 billion × 2 bytes = 16 billion bytes ≈ **16 GB**.

My Mac has 8 GB, so the normal 8B model **does not fit**, like pouring 40 litres into a 20-litre bucket.

There are two ways to make it fit:

1. **Fewer weights:** use a smaller model (for example 3B instead of 8B). It's less capable.
2. **Less space per weight:** this is **quantization**. If each weight takes 0.5 bytes instead of 2, then 16 GB becomes about **4 GB**, and it fits. (I worked this out myself.)

---

## Step 2: Fewer bits means fewer possible values

With *n* bits you can write 2ⁿ different values:

| Bits per weight | Different values possible |
|---|---|
| 1 | 2 |
| 2 | 4 |
| 3 | 8 |
| 4 | 16 |
| 8 | 256 |
| 16 | 65,536 |

These are two different counts:

- **How many weights the model has** (for example 500 million). Quantization does **not** change this.
- **How many different values each weight is allowed to be** (65,536 in 16-bit, 16 in 4-bit). Quantization **does** change this.

Analogy: 500 students. With exact marks, each can score anything from 0.00 to 100.00. With letter grades, each gets one of A to F. It's still 500 students; each one is just described more roughly, and many share the same grade.

---

## Step 3: Rounding to the nearest allowed value

A real weight looks like `0.4823`, which is very precise. If only a few values are allowed, we pick the **closest** one.

Example with 3 bits (8 allowed values):

| position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| allowed value | −1.2 | −0.9 | −0.6 | −0.3 | 0.0 | 0.3 | 0.6 | 0.9 |

- `0.4823` is past the halfway point 0.45, so it is closer to **0.6**. We store position 6.
- When used, the weight is now 0.6 instead of 0.4823, which is off by about **0.12**. That is the **rounding error**.
- Every weight gets a little bit wrong like this. With millions of weights, the model's answers get somewhat worse. **That's the price of fitting in memory.**

---

## Step 4: The allowed values must fit the weights

My table above (−1.2 to 0.9, spaced 0.3 apart) was made up. Suppose a layer's weights are all tiny, between −0.1 and +0.1 (like `0.09`, `0.03`, `−0.07`):

- They are all closest to **0.0**, so they **all become 0**.
- A weight of 0 means "ignore this input completely", so that layer stops doing anything useful. Very bad.

**Fix:** spread the allowed values over the range where the weights actually are. For weights between −0.1 and +0.1, put the 8 values between −0.1 and +0.1 (about 0.03 apart). Now each weight lands near a different value.

(My own idea, putting more allowed values where most weights are, is also used by a real 4-bit format.)

---

## Step 5: Each layer gets its own scale

Different layers have weights of different sizes. One shared table can't suit them all: if it's fitted to a layer with big weights, a layer with small weights gets crushed to 0 (Step 4 again). So **each layer gets its own scale**.

### The recipe (in my own words)

1. Pick a number for the layer: the **scale**.
2. Divide each weight by the scale.
3. Round to the nearest whole number. That is the **code**. Save it.
4. To use the weight later: **weight ≈ code × scale**.

The goal: change the weights as little as possible while saving each one in very few bits.

### Worked examples (3 bits, so codes from −4 to 3)

**Layer A** (small weights), scale = 0.03:

| weight | ÷ 0.03 | code saved | back: code × 0.03 |
|---|---|---|---|
| 0.09 | 3.0 | 3 | 0.09 |
| 0.03 | 1.0 | 1 | 0.03 |
| −0.07 | −2.33 | −2 | −0.06 |
| 0.05 | 1.67 | 2 | 0.06 |

**Layer B** (big weights), scale = 0.4:

| weight | ÷ 0.4 | code saved | back: code × 0.4 |
|---|---|---|---|
| 1.2 | 3.0 | 3 | 1.2 |
| −0.5 | −1.25 | −1 | −0.4 |
| 0.8 | 2.0 | 2 | 0.8 |

**Layer C** (I did this one), scale = 0.2: weights `0.6, −0.2, 0.35` → codes `3, −1, 2` → back `0.6, −0.2, 0.4`.

### What actually gets saved in the file

For each layer: **one code per weight + one scale**. Layer C saves 3 codes + 1 scale = **4 numbers**.

The scale is what gives the codes meaning: code `3` means 0.09 in layer A but 1.2 in layer B.

### Why codes for 3 bits are −4 to 3 (and −8 to 7 for 4 bits)

- 3 bits give exactly 8 codes (2³ = 8). Weights can be positive or negative, so the codes go on both sides of 0: −4, −3, −2, −1, 0, 1, 2, 3. That's 8 numbers.
- −4 to 4 would be 9 numbers, one too many. By convention, the extra one goes on the negative side.
- 4 bits give 16 codes: **−8 to 7**.
- Codes are always plain neighbouring whole numbers. **The spacing between allowed values is entirely the scale's job.** Codes −16, −14, …, 14 with scale *s* would give the same 16 values as −8 … 7 with scale 2*s*, so there's nothing to gain.

### How the scale is chosen

**Rule:** put the biggest weight on the biggest code. **scale = biggest weight ÷ biggest code.**

Example: biggest weight 5.0, biggest code 3 → scale = 5.0 ÷ 3 ≈ 1.7.

Why the biggest code and not, say, 2? 5.0 ÷ 2 = 2.5 would also fit, but then the allowed values are 2.5 apart instead of 1.7, so everything is rounded more roughly and code 3 is wasted. **The biggest code gives the smallest scale, which means the finest steps and the smallest errors.**

### Weights stay put; the input numbers move

```
prompt numbers → [layer 1, its own weights] → new numbers → [layer 2, its own weights] → … → answer
```

- **Weights** live inside their layer and never move.
- **The prompt's numbers** flow from layer to layer and get multiplied by each layer's weights.
- Rounding is done to the **weights only, once, before the model runs.** A weight is never re-rounded in the next layer.

---

## Step 6: Groups, so one outlier can't ruin a whole layer

**The problem:** one layer has hundreds of small weights (0.09, 0.03, −0.07 …) and one outlier, 5.0. The scale must fit 5.0, so scale ≈ 1.7. Then 0.09 ÷ 1.7 ≈ 0.053, which rounds to code 0. **All the small weights become 0**, and only the big one survives. (I worked this out.)

**Fix 1 (my own idea, and a real technique):** take the few outlier weights out, keep them precise and separate, and quantize the rest normally.

**Fix 2 (what most tools do):** the Step 5 idea, applied inside a layer. Chop the layer into **groups** of 128 weights, and give **each group its own scale**. The outlier only spoils its own group.

Example: a layer with 1,280 weights → 1,280 ÷ 128 = **10 groups**. The 5.0 is in 1 group (rough scale); the other **9 groups** keep small, precise scales.

That is all **"group size 128"** means: **one scale for every 128 weights.**

### Is storing a scale for every group expensive? No.

For one group of 128 weights (I calculated this):

| | bits |
|---|---|
| 128 codes × 4 bits | 512 |
| + 1 scale × 16 bits | 16 |
| **quantized total** | **528** |
| original: 128 weights × 16 bits | 2,048 |

528 is about **a quarter** of 2,048, and the scale is only about 3% of it. **Small cost, big saving.**

### Why a 4-bit code needs 4 bits (not 3)

What matters is not "how big is the biggest code" but **how many different codes we need**. We need 16 (−8 to 7). 3 bits give only 8 patterns; 4 bits give 16:

```
0000 0001 0010 0011 0100 0101 0110 0111 1000 1001 1010 1011 1100 1101 1110 1111
```

Everyone agrees on which pattern means which code. One simple rule: **read the pattern as a normal number, then subtract 8.** `0000` → −8, `1000` → 0, `1111` → 7. That's how negative codes are written in bits.

### How a decimal (like a scale, or an original weight) fits in 16 bits

Picture a fixed, agreed list of 2¹⁶ = **65,536 decimals**. Each 16-bit pattern points to one entry. Every 16-bit weight or scale is one of those 65,536 decimals.

- The list isn't stored anywhere. A fixed rule built into the chip computes any entry.
- The entries are packed closely near 0 and spread out for big numbers (which suits weights, since most are small).
- So even the original model "rounds" each weight to one of 65,536 values. That's just so fine that we call it precise. 4-bit quantization squeezes this to 16 values per group.

---

## Step 7: How much worse does the model get? (perplexity)

**First rule of a fair test (my idea):** give both models the **exact same input**.

Human judgment works but is slow and people disagree, so we grade automatically:

- At every step the model gives a **probability for every possible next token** ("The capital of France is ___": Paris 0.90, Lyon 0.04, …).
- Quantization doesn't retrain the model or change its knowledge. Same model, slightly rounded weights, so the probabilities shift a little (Paris 0.9 → maybe 0.7).
- **My idea, which is the real method:** look at the probability the model gives to the **true** next word, on lots of real text (like Wikipedia) where we know the true word.
- Why not just check "is the top word right?" Because 0.9 and 0.7 both still pick Paris. Probabilities catch damage long before answers turn wrong.

**Perplexity** turns this into one score:

1. On real text, record the probability given to the true next word at every position.
2. Combine them into one typical probability (a special kind of average).
3. **Perplexity = 1 ÷ that typical probability.**

Meaning: "the model is as unsure as if it were choosing among this many words." **Lower is better.**

| typical probability of the true word | perplexity |
|---|---|
| 0.5 | 2 (deciding between ~2 words) |
| 0.25 | 4 |
| 0.1 | 10 (deciding among ~10 words) |

Our experiment (Qwen2.5-0.5B):

| model | perplexity |
|---|---|
| original (16-bit) | 16.52 |
| 4-bit, smart rounding (GPTQ) | 18.18 |
| 4-bit, simple rounding | 21.72 |

### The red flag that revealed the bug

Before the fix, the 4-bit model scored **exactly 16.52, the same as the original**, and wrote identical sentences. Rounding changes every weight, so the score **must** change. Identical = the rounding never happened during the test.

**My question: "If it scored that well, why fix it and make it worse?"**
Answer: the fix didn't make the model worse; it made the **test honest**. Exam analogy: the teacher graded the topper's sheet instead of mine by mistake. Fixing that doesn't make me less smart; it shows my real marks. The bug made the test grade the **original** model while calling it the 4-bit one.
Proof: the saved 4-bit model, loaded fresh from its file and tested, scores **21.72**. That's the real 4-bit model, the one I'd actually run. Honest numbers matter: believing 4-bit is "free" would hide that GPTQ (18.18) is much better than simple rounding (21.72) at the same size.

---

## Step 8: How the computer tests a 4-bit model (fake quantization)

Right after quantizing, the model in memory still holds the **original 16-bit weights**, and my Mac can only multiply normal decimals, not 4-bit codes. The trick (I worked it out):

**Right before each layer does its multiplication:**

1. take the original weights,
2. divide by the group's scale and round → codes,
3. multiply back (code × scale) → **rounded weights** (ordinary decimals),
4. multiply the input numbers by those **rounded weights**.

The result is exactly what a real 4-bit model would give, using only normal multiplication. This is called **fake quantization** (also "QDQ": quantize, then dequantize). "Fake" because the model is still stored in 16 bits but *behaves* like the 4-bit one.

**Key detail:** the rounded weights are a **temporary separate copy**, made just for that one multiplication. The original weights stay untouched.

---

## Step 9: The bug and the fix (everything put together)

### Why every read made a fresh copy: offloading

Offloading is the second trick for running a model that doesn't fit in memory (quantization is the first):

- Keep the weights in a big, slow storage area (normal memory, or even the disk).
- Copy a layer's weights onto the fast chip **only when that layer runs**, then throw that copy away to free space.

So in that setup, **every read of a layer's weights made a brand-new copy.**

### What went wrong

1. Fake quantization made the **rounded copy**: **box A**.
2. The multiplication then read the layer's weights again, and offloading handed back **a fresh copy of the original weights**: **box B**.
3. The multiplication used **box B**, so no rounding was applied.

So the test was really measuring the **original** model and showed **16.52**, the original's score, while calling it the 4-bit model.

### The fix

Make the multiplication use **box A**. In the real code, one line wraps the calculation: `with disable_offloading():`. It means *"while this one calculation runs, hand back the **same** copy every time it's asked."* The rounding lands on that copy, and the multiplication reads that same copy. In Python terms: `b = a` (same box), not `b = a[:]` (fresh copy).

After the fix, the honest score was **21.72** (about 5 more words of uncertainty), which matches the saved 4-bit file tested on its own.

### Why it hid for so long

- No error message: the code ran fine, it just used the wrong box.
- On some setups, reading the weights doesn't make a new copy (when everything stays in one place), so the bug didn't show up there.
- Smarter rounding (GPTQ) **overwrites** the stored weights with already-rounded values, so even box B was rounded, and its score was unaffected (18.18 both before and after).
- Saved files were always correct. Only the in-memory test was wrong.

### My follow-up questions after Step 9

**Where are the "slow storage" and the "fast chip"?** Not ROM. On a server with a GPU: the GPU's own memory is fast but small; normal RAM (and the disk) is bigger but slower for the GPU. Offloading keeps weights in RAM and copies each layer onto the GPU just before it runs. On my Mac, the CPU and the graphics chip (**MPS**) share the same 8 GB, but the software still treats "CPU side" and "MPS side" as two places, so it still made a fresh copy on every read. That's why the bug showed up on my Mac.

**Was using box B intentional?** No, an accident. That code's whole job was to apply the rounding. The author's comment "onload once" shows they expected to read the weights one time and reuse them. Offloading quietly turned the second read into a new box.

**How did the model fit in my 8 GB?** We used a **small** model on purpose: Qwen2.5-**0.5B** → 0.5 billion × 2 bytes ≈ **1 GB**. It fits easily. An 8B model (16 GB) would not. The experiment was a practice run to learn the technique and measure it honestly.

**What did we download, and what is "the 4-bit model"?**
- Downloaded: the **original 16-bit model** (about 1 GB).
- We quantized it ourselves and **saved a 4-bit file** (about 0.44 GB: codes + scales). That file is the real 4-bit model.
- Fake quantization is only the **in-memory test** right after quantizing. The bug broke that test, not the saved file.
- Using the original weights while calling it "4-bit" would give no memory saving and would hide the rounding error. The whole deal of 4-bit is: accept a little error, get a model about 4× smaller.

---

## Hands-on: running a 4-bit model on my Mac (Ollama)

**Ollama** = an app that downloads and runs models locally. Models from Ollama usually come **already quantized**.

**What was already on my Mac:** `gemma4:26b`, an 18 GB file. At 16 bits it would be 26B × 2 = 52 GB, so 18 GB means it's already quantized (about 5.5 bits per weight). It's still far over my ~4 GB budget, so it won't run properly. (It also takes 18 GB of disk; I can remove it with `ollama rm gemma4:26b` if I want the space.)

**Practical memory rule for my 8 GB Mac:** macOS and apps use ~3–4 GB, and the model needs extra working memory. So **keep the model file to about half of memory (~4 GB) or less.** That's about a 4-bit 7B–8B model.

Commands I ran:

```bash
ollama pull qwen2.5:3b     # download (1.9 GB)
ollama list                # list downloaded models and sizes
ollama show qwen2.5:3b     # details: parameters, quantization, ...
ollama run qwen2.5:3b      # chat in the terminal; /bye to exit
ollama ps                  # (in a 2nd tab while it runs) memory actually in use
```

**My prediction vs reality:** I predicted 3B × 0.5 bytes = 1.5 GB. The file was **1.9 GB**. Why (my guesses were right):

- **Scales** for every group of weights: a small part (~3%).
- **Not everything is 4-bit:** the format keeps important layers (like the big embedding table) at higher bits (~6). This is most of the extra. Also, "3B" is rounded; it's really 3.1B weights.
- (Same lesson as our experiment: our 4-bit file was 0.46× the original, not 0.25×, because the embedding wasn't quantized.)

**`ollama show` lines:**

| Line | Meaning |
|---|---|
| parameters 3.1B | 3.1 billion weights |
| context length 32768 | max tokens it can read at once (my messages + its replies) |
| embedding length 2048 | each token becomes a list of 2,048 numbers |
| quantization Q4_K_M | **Q4** = mostly 4-bit codes; **K_M** = a "mixed" recipe keeping some layers at higher bits (like my outlier idea) |

**`ollama ps` while chatting:**

| Column | Value | Meaning |
|---|---|---|
| SIZE | 2.2 GB | memory in use: 0.3 GB more than the file, for **working space** (mostly the memory of the conversation so far) |
| PROCESSOR | 100% GPU | the whole model fit on the Mac's graphics chip; **no offloading needed** |
| CONTEXT | 4096 | how many tokens of conversation it's set up to remember (default, smaller than the 32,768 max) |
| UNTIL | 4 minutes | memory is freed after 5 idle minutes |

If a model were too big, `PROCESSOR` would show something like `40%/60% CPU/GPU`. That's **offloading** (Step 9) happening live.

### Experiment: how much memory does the conversation take? (context window)

- **Context window** = how many tokens of conversation the model is set up to remember. The model allows 32,768, but Ollama defaults to **4,096** to save memory: most chats are short, and on a small Mac a big context could push the model into offloading and make it slow.
- I raised it inside the chat with `/set parameter num_ctx 32768` (it lasts only for that chat), sent a message, and ran `ollama ps`:

| context | memory in use | processor |
|---|---|---|
| 4,096 tokens | 2.2 GB | 100% GPU |
| 32,768 tokens (8×) | 3.2 GB | 100% GPU |

- My prediction was 4.3 GB (1.9 + 0.3 × 8). Too high, because I assumed all of the extra 0.3 GB was conversation memory.
- **Solving it (two equations, two unknowns):** F = fixed part, C = conversation memory at 4,096 tokens:
  - F + C = 2.2 and F + 8C = 3.2 → 7C = 1.0 → **C ≈ 0.14 GB**, **F ≈ 2.06 GB**.
  - So only ~0.14 GB of the 0.3 GB was conversation memory; the other ~0.16 GB is fixed working space that doesn't grow.
  - At 32,768 tokens, conversation memory = 8C ≈ 1.14 GB.
  - Per token: 0.14 GB ÷ 4,096 ≈ **35 KB per token** of conversation. That's why very long contexts are expensive.

**Memory while running = weights (file) + fixed working space + conversation memory (grows with context).**

### Experiment: the 7B model (pushing the limit)

**New fact:** my Mac's graphics chip can't use all 8 GB. macOS lets it use only about **5 GB** (a rough figure).

My predictions (written before running): file ≈ 4.7 GB (7.6B × 0.5 bytes = 3.8, × 1.25 like the 3B); memory 5–5.5 GB; offloading (the memory prediction is above the ~5 GB limit); slower than the 3B.

Results (`ollama pull qwen2.5:7b`, `ollama run qwen2.5:7b`, `ollama ps`):

| | 3B | 7B |
|---|---|---|
| file | 1.9 GB | 4.7 GB (2.5× bigger) |
| memory in use (4,096 context) | 2.2 GB | **5.2 GB** |
| processor | 100% GPU | **12%/88% CPU/GPU** (offloading, live) |
| load time | 2.7 s | 13.8 s |
| reading the prompt | 144 tokens/s | 55 tokens/s |
| **writing the answer** | **24.2 tokens/s** | **5.8 tokens/s** (~4× slower) |

Speed measured with `ollama run <model> --verbose "<prompt>"` → look at **eval rate** (writing speed). "Prompt eval" = reading my prompt (fast: all tokens together). "Eval" = writing (slower: one token at a time, each depending on the last).

- If speed only depended on size: 24 ÷ 2.5 ≈ 10 tokens/s expected. It got **5.8**. The extra slowdown is the **12% on the CPU**. **Offloading lets a model run, but costs speed.**
- Quality (same prompt, my judgment): I preferred the 7B's answer (clearer, more precise). But it gave 2 sentences when asked for 3; the 3B gave exactly 3. You can grade on different things (clarity vs following instructions), and models can win on different ones.

### Why writing speed follows file size (and quantization's second benefit)

- **For every single token, the chip must read every weight from memory once.** Memory reading has a speed limit (M1: roughly 68 GB/s).
- 3B check: 1.9 GB × 24 tokens/s ≈ **46 GB/s**, already close to the limit. So the chip spends most of its time **fetching weights**, not multiplying.
- Analogy: a cook who walks to the store for every ingredient of every dish; the walking takes longer than the cooking.
- Offloading (the CPU share) explains only part of the slowdown. The bigger reason applies even at 100% GPU: **more bytes per token = slower.**

**Two different numbers (my question):** ~68 GB/s is the M1's hardware **limit** (Apple's published memory speed; bigger chips and data-center GPUs are much faster). ~46 GB/s is what my 3B run actually **used**, worked out from my own measurement (1.9 GB × 24.2 tokens/s).

**My estimate for a 16-bit 3B (6 GB):** 46 ÷ 6 ≈ **7.7 tokens/s** vs 24 for 4-bit, so 4-bit is ~3.1× faster, matching its ~3.2× smaller file. (The real 16-bit 3B would be even slower: 6 GB is over the ~5 GB GPU limit, so it would be partly offloaded.)

### Experiment: 8-bit vs 4-bit, same 3B model (a perfectly fair test)

Same model, same prompt; **only the number of bits differs**. Downloaded with `ollama pull qwen2.5:3b-instruct-q8_0` (after removing the unused 18 GB Gemma with `ollama rm gemma4:26b`, which took disk from 8.4 → 26 GB free).

| model | file | memory in use | processor | writing speed |
|---|---|---|---|---|
| 3B, 4-bit | 1.9 GB | 2.2 GB | 100% GPU | 24.2 tokens/s |
| **3B, 8-bit** | **3.3 GB** | **3.5 GB** | **100% GPU** | **13.65 tokens/s** |
| 7B, 4-bit | 4.7 GB | 5.2 GB | 12%/88% CPU/GPU | 5.8 tokens/s |

My predictions: 100% GPU ✓; speed 46 ÷ 3.3 ≈ **14 tokens/s** → measured **13.65** ✓ (my speed rule works); quality "should be better" → after reading both: **about the same; can't be sure from one prompt.** To know for sure: many prompts, or perplexity on lots of text.

**Takeaway for my 8 GB Mac:** 4-bit 3B is ~1.8× faster than 8-bit with no visible quality loss, which is why 4-bit is the usual choice on small machines. 8-bit is closer to the original but slower. 4-bit 7B is "smarter but slow" (it gets offloaded).

**New words:**
- **base model** = trained only to continue text (our experiment's Qwen2.5-0.5B just continued "The key idea behind quantizing a neural network is…").
- **instruct model** = a base model trained further on question/answer examples, so it follows instructions and chats. Ollama chat models are instruct versions.
- **`--verbose`** = "print extra details" (Ollama shows timing and speed stats).

**Second benefit of quantization: speed.** Smaller file → less to read per token → faster writing. 4-bit is a quarter of the reading of 16-bit. Reducing the bytes moved per token is at the heart of **efficient LLM inference** research.

**New word:** **activations** = the flowing numbers (my prompt's numbers as they pass from layer to layer), as opposed to the fixed weights.

---

## Review: answering like a maintainer

**My key question: "If I download a 4-bit model, why would this code matter?"** It doesn't. A downloaded quantized model (like my Ollama ones) already holds codes and scales, so no fake quantization happens and there's no bug. The bug only hits someone who **makes** a quantized model and **tests it in memory right away**.

Bakery analogy: customers buy finished bread (downloaded model, fine). The baker taste-tests in the kitchen before selling, and the bug made the baker **taste the old dough instead of the new bread**. The bread (saved file) was always fine; the taste report was wrong, and wrong reports lead to wrong decisions ("simple 4-bit rounding loses nothing", which is false).

**Facts to get exactly right:**
- The bug was **not** in today's Ollama runs (ready-made models). It was in **Experiment 01**: we quantized **Qwen2.5-0.5B** ourselves with **llm-compressor** (which uses the **compressed-tensors library**, a library, not an algorithm) and tested in memory.
- What we reverted to prove the fix was the **unit test** (a tiny automated check on one layer): it **failed** without the fix and **passed** with it. We didn't re-run perplexity on the old code; the original 16.52 for the 4-bit model *was* the old code's result.

**Was the bug in simple rounding but not in GPTQ? No.** The bug was in the **testing step** (fake quantization in the in-memory test), which **both** methods go through. It just did **no harm** to GPTQ:
- Simple rounding keeps the **original** weights in storage and rounds on the fly → the test read a fresh, **unrounded** copy → wrong score.
- GPTQ **overwrites storage with already-rounded weights** → the test still read a fresh copy (the bug still happened), but that copy was **rounded** → correct score.
- Bakery: both bakers tasted from the storeroom by mistake. One storeroom still held dough (wrong report); the GPTQ baker had already replaced the dough with finished bread (correct by luck).
- If GPTQ rounded on the fly instead, the buggy test would have shown ~16.52 for it too. **The rounding still happens and gets saved correctly. The bug only made the in-memory test blind to it.**

**Model answers:**

> **Q1, what's the bug?** "After quantizing, the in-memory test is supposed to use the rounded weights (fake quantization). With an offloaded model, each read of the weights makes a fresh copy: the rounding landed on one copy, but the multiplication read another, unrounded one. So the '4-bit' model was secretly tested as the original. You notice it because its score (16.52) and sentences exactly match the original."
>
> **Q2, why doesn't everyone hit it?** "It only appears when you quantize a model yourself and evaluate it in memory right away, while the model is offloaded, using a method like simple rounding that relies on fake quantization. People who download ready-made quantized models, or use GPTQ (which writes rounded weights permanently into storage), never hit it."
>
> **Q3, how do you know the fix works?** "Two checks. A new unit test fails without the fix and passes with it. And the saved 4-bit checkpoint, loaded fresh from disk, scores 21.72, matching the fixed in-memory result; the unaffected scores (16.52 original, 18.18 GPTQ) didn't change."

---

## Maintainer review, the "shelf", and preparing the PR

### What happened on the issue

- The maintainer of the offloading code (author of PR #614) agreed with the diagnosis, assigned the issue, and raised one concern about nested use (below).
- I replied with evidence that the existing code already handles that case. The sections below explain the concern and the evidence.

### New words

| Word | Plain meaning |
|---|---|
| **tensor** | a grid of numbers stored as one object. A layer's weight matrix is one tensor. In our box picture: a **box** of numbers. |
| **context** | a `with …:` block, i.e. the indented code under it |
| **context exit** | the moment Python leaves that block |
| **forward** | running a layer's calculation (input × weights → output) |
| **MPS** | "Metal Performance Shaders": Apple's way of running math on the Mac's built-in **GPU**. `"mps"` in PyTorch = "use the Mac's GPU". |
| **fork** | my own copy of a project on GitHub. Outsiders can't push to vllm-project directly, so a PR comes from a fork. |
| **rebase** | replay my commit on top of the newest upstream code, so the branch is up to date |
| **PR (pull request)** | a *proposal* to change the code. Opening one needs no permission; only **merging** needs a maintainer. |

### The "shelf" (`keep_onloaded_values`)

- **Normally (no `with` block): no shelf.** Each read of a layer's weights makes a temporary copy on the fast chip, uses it, and throws it away.
- **Inside `with disable_offloading():`** copies are **kept on a shelf** and reused; every read of the same weights gets the **same box**.
- **When that block ends**, the whole shelf is emptied with one line (base.py line 290): `OffloadCache.keep_onloaded_values.clear()`.
- How long things stay on the shelf depends on **how much code the block wraps**: one layer (my fix), or a big chunk of work. Real example: llm-compressor's **GPTQ** code (`modifiers/gptq/base.py`, line 319) wraps a whole batch of layers in its own `with disable_offloading():`.

### The review concern, in plain words

> *"disable_offloading will currently reset all tensors after context exit, meaning that if forward is called within an existing disable_offloading context, the exit of the inner context will reset the outer context, leading to major performance degradation."*

- **Outer block** = someone else's big `with disable_offloading():` (like GPTQ's). **Inner block** = my fix's `with`, running inside it.
- The worry: when my **inner** block ends, it empties the **whole** shelf, including copies the **outer** block still needs. Then they'd have to be **copied from RAM to the GPU again**, which is slow ("performance degradation"). The numbers would still be right, just slower.
- Two options were suggested: **(1)** find an efficient way for the inner block not to reset the outer one, or **(2)** only enter the inner block if one isn't already running.

### Why it doesn't happen: option 2 is already built in

```python
if not OffloadCache.offloading_disabled:   # no shelf yet?
    ...create the shelf...
    ...on exit → empty the shelf (line 290)
else:                                       # a shelf already exists (outer block)
    yield                                   # just run the code: no new shelf, no emptying
```

`offloading_disabled` is a True/False flag meaning "a shelf currently exists". In the nested case the inner block takes the `else` path, so it never empties the outer shelf.

### What my fix actually changes

Only two real changes in `quantized_forward` (`forward.py`):

1. One import: `from compressed_tensors.offload import disable_offloading`
2. One `with disable_offloading():` line wrapped around the existing code. The old lines just move one indentation step right, plus a 3-line comment explaining why.

Inside that block, **read #1** (`weight = self.weight  # onload once`) puts the copy on the shelf, the rounding is applied to it, and **read #2** (hidden inside PyTorch's multiplication, `self.__class__.forward`) gets the **same** copy. My block is the **outer** one for those two reads, but the **inner** one if GPTQ's block is already running (then it does nothing extra).

### Why not option 1?

1. The problem it solves **doesn't happen** (the `else: yield` path; proven by the nested test and the timing below).
2. It would mean rewriting **shared offloading code** (`base.py`) that every offloaded model uses and that is being reworked in an open PR (#997). Risky, likely to conflict.
3. **Small changes get merged faster.** Mine is one `with` line + tests.
4. It wouldn't make anything more correct or faster.

**Alternative also rejected:** skip the second read by doing the multiplication myself with the rounded weight. The function must work for Linear **and** Embedding layers (and subclasses), which is why it calls `self.__class__.forward`. That design was chosen deliberately in #614.

### Tests I ran (re-run on the latest upstream, commit `52a02594`)

| Test | Proves | Result |
|---|---|---|
| new offload test, with the fix | rounding is used on offloaded layers | pass (2 cases) |
| same test, fix removed | the test really catches the bug | fails, as it should |
| nested test (answers the review concern) | my block doesn't empty an outer shelf | pass; **fails** if I deliberately break that |
| the issue's repro script | the bug's symptom is gone | offloaded result matches (0.0552…) |
| all of `test_forward.py` | nothing else broke | same 26 Mac-only failures as `main`; 102 pass |
| all offload tests | offloading not broken | 238 pass; the failures also fail on `main` or are flaky (pass alone 3/3) |
| 5 quality tools (black, isort, flake8, copyright, lint_cuda) | code style matches the project | all pass |

A test that **passes on `main` too** can still be useful: the nested test isn't there to catch the original bug, but to catch anyone who later breaks the nesting case. To prove a test is useful, break the thing it guards and check that it fails.

### Speed: with vs without the fix (2048×2048 layer, 4-bit, 30 calls, run twice)

| Situation | Without fix | With fix |
|---|---|---|
| RAM → Mac GPU | ~12.0 ms/call, **2 copies**, 4-bit **not** applied | ~10.3 ms, **1 copy**, 4-bit applied (~14% faster) |
| disk → CPU | ~8.2 ms, **2 copies**, 4-bit not applied | ~6.7 ms, **1 copy**, 4-bit applied (~15–20% faster) |
| inside an outer block (like GPTQ) | ~8.6 ms | ~8.6 ms (no difference) |

- The **solid fact** is the copy count, which I measured directly: **2 → 1**. One fewer copy explains the time saved.
- Laptop timings are noisy (±1 ms between runs), so the percentages are rough.
- **Lesson:** "should be faster in theory" isn't something to put in a PR until it's measured.

### The PR is open

- **[vllm-project/compressed-tensors#1001](https://github.com/vllm-project/compressed-tensors/pull/1001)**, opened from my fork. It says `Fixes #985`, so the issue **closes automatically when the PR is merged**.
- Before opening, I checked it against the **latest** upstream `main` and against **other people's open PRs** touching the same files: no new conflicts caused by my change.
- **CI** ("continuous integration") = the project's servers automatically run all checks on every PR. **DCO** passed right away (my `Signed-off-by` matches the commit author). The GPU tests run on NVIDIA hardware I don't have, which is the one environment my Mac couldn't test.
- Status: waiting for CI and maintainer review.

---

## Side lesson: Python "box and tag" (this is the heart of the bug we fixed)

```python
a = [1, 2]
b = a          # does NOT copy: a second name tag on the SAME list
b.append(3)
print(a)       # [1, 2, 3]  ← a changed too!

a = [1, 2]
b = a[:]       # a[:] = a slice of the whole list = a NEW copy
b.append(3)
print(a)       # [1, 2]     ← a is untouched
```

- A list is a **box**; a variable name is a **tag** stuck on a box.
- `=` never copies. It just sticks another tag on the same box.
- `a[:]` builds a new box (a copy).
- `a is b` asks "same box?". `a == b` asks "same contents?".

My check: `x = [5, 6]; y = x; z = x[:]; z.append(7); y.append(8)` gives x = y = `[5, 6, 8]` and z = `[5, 6, 7]`.

**The link to the bug:** the code rounded the weights on **one copy**, but the next step read **a fresh, unrounded copy** and used that. The rounding was lost, and the "4-bit" model was secretly tested as the original. The fix makes both steps use **the same box**.

---

## Key points to remember

1. `b = a` doesn't make a new list. It's the same list with two names.
2. 16 bits = 2¹⁶ = 65,536 possible values.
3. A 4-bit model still has all its weights (500 million); each one can only be one of 16 values.
4. Weights stay in their layer and are rounded once. The prompt's numbers are what travel.
5. We divide by the **scale** (one per group); the rounded answer we save is the **code** (one per weight). ₹ notes: scale = note value, code = how many notes.

---

## Walkthrough of my own `quantize.py`

Before publishing Experiment 01 I'm going through the script line by line, so I can explain everything in the repo.

### The five steps of `main()`

1. **Load** the tokenizer and the model (lines 109–111)
2. **Quantize** with the chosen scheme (skipped for `baseline`)
3. **Measure** perplexity on WikiText-2 and generate one sample sentence
4. **Save** the model to `models/` and measure its size on disk
5. **Record** the numbers in `results/<scheme>.json`

### Tokenizer: the translator between text and numbers

```python
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
```

- `AutoTokenizer` is a **class**. `from_pretrained` is a **method** (a function belonging to the class). It downloads that model's tokenizer files the first time, reuses them after that, and builds a tokenizer **object**. "Auto" means it picks the right kind by itself (here `Qwen2Tokenizer`).
- A model only does maths, so the tokenizer turns text into numbers (token ids) and back again.
- My prompt became 10 tokens: `The`, ` key`, ` idea`, ` behind`, ` quant`, `izing`, ` a`, ` neural`, ` network`, ` is` → `785, 1376, 4522, …`. Rare words get split into smaller pieces.
- Qwen's vocabulary has **151,665** pieces. That's why its embedding table is huge (about 136M of its 494M weights).

### Model and dtype

```python
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32)
```

- **Causal** (not "casual") LM means it predicts the next token using only the tokens before it.
- `torch` is PyTorch, the maths library. **dtype** = data type, i.e. how many bits each weight gets.

| stored as | bytes per weight | 494M weights |
|---|---|---|
| float32 | 4 | about 1,885 MB |
| bfloat16 (16-bit) | 2 | 942 MB (my baseline row) |
| int4 (4-bit) | 0.5 | about 240 MB if *everything* were 4-bit |

- The script **computes in float32** so that no extra rounding sneaks in from the maths. It **saves in bf16**, the usual serving format, so the sizes compare fairly.

### W4A16: W = weights, A = activations

- **Activations** = the numbers that flow from layer to layer (the "prompt's numbers that travel" from Step 5). Weights stay put; activations move.
- **W4A16**: weights in 4 bits, activations stay 16-bit. This saves memory (the file shrinks).
- **W8A8**: weights *and* activations in 8 bits. This can also make the maths faster on chips with 8-bit maths units. In my results, almost all of W8A8's quality loss came from the activations (+0.46 of the +0.48).

### CPU or MPS? (checked by running it)

- My M1 has a **CPU** (a few strong cores) and a **GPU** (many small cores, good at matrix maths). **MPS** (Metal Performance Shaders) is how PyTorch uses the Mac's GPU. Device names: `"cpu"`, `"mps"`, `"cuda"` (NVIDIA).
- Device check: the **baseline ran on CPU**. After `oneshot`, the **quantized models ran on MPS**, with weights kept in normal memory and each layer copied onto the GPU when it runs. That copying is exactly the offloading that caused the bug.
- So the baseline and quantized numbers were measured on different devices. This is probably a tiny effect, but it isn't measured yet. To do: run the baseline on MPS too.

---

## Where I am on the map

| Step | Topic | Status |
|---|---|---|
| 1 | Model size = number of weights × space per weight | done |
| 2 | Fewer bits → fewer allowed values per weight | done |
| 3 | Rounding to nearest, and rounding error | done |
| 4 | Fitting the allowed values to the weights | done |
| 5 | Each layer gets its own scale | done |
| 6 | Finer still: one scale per small group of weights ("group size 128") | done |
| 7 | How much worse does the model get? (the score) | done |
| 8 | How the computer tests a 4-bit model before saving it (fake quantization) | done |
| 9 | Where the bug came from, and the fix | done |

**All 9 steps done.** I can now explain the whole experiment and the bug from scratch.

---

## Practice questions (answers below)

1. How much memory does a 3B model need at 2 bytes per weight? And at 4 bits per weight?
2. How many different values can a 5-bit weight have?
3. With scale 0.5, what code do you save for weight 1.3? What comes back?
4. Why can't one scale serve every layer?
5. After `p = [9]; q = p; q.append(1)`, what is `p`?
6. Model X gives the true next word probability 0.5, model Y gives 0.1. Perplexities? Which is better?
7. For one group of 128 weights at 4 bits, how many bits for codes + scale? How does it compare with the original?
8. What is fake quantization, and why is the rounded copy temporary?
9. In one sentence: what was the bug, and what did the fix change?
10. Why was the GPTQ score unaffected by the bug?

**Answers:**
1. 3 billion × 2 bytes = 6 GB. At 4 bits (0.5 bytes): 1.5 GB.
2. 2⁵ = 32.
3. 1.3 ÷ 0.5 = 2.6 → code 3 → back 1.5 (off by 0.2).
4. Layers have weights of different sizes. A scale that suits big weights crushes small ones to 0.
5. `[9, 1]`, because `q` is the same box as `p`.
6. X = 2, Y = 10. X is better (less unsure).
7. 512 + 16 = 528 bits vs 2,048 originally, about a quarter.
8. Right before each multiply: divide by scale, round, multiply back, and use those rounded weights. It's temporary so the original weights stay untouched.
9. The rounding was applied to one copy (box A), but the multiply read a fresh original copy (box B). The fix makes every read during that calculation return the same copy.
10. GPTQ writes already-rounded values into the stored weights, so even the fresh copy was rounded.
