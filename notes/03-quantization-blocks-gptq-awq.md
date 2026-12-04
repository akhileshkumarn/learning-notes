# Quantization revision: blocks, outliers, Q4_0, GPTQ, AWQ

Written from my own answers.
Earlier notes: [02-quantization-from-scratch.md](02-quantization-from-scratch.md).

---

## (a) The quantize procedure

1. **Choose the block size**, i.e. how many weights share one scale (Q4_0 uses 32).
2. **Find the absolute maximum** weight in the block (ignore the sign: −0.42 counts as 0.42).
3. **Scale = absolute maximum ÷ top of the range.**
   - The top of the range for b bits is **2^(b−1) − 1**:

   | Bits | Whole numbers available | Divide by |
   |---|---|---|
   | 8 | −128 … +127 | 127 |
   | 4 | −8 … +7 | 7 |
   | 2 | −2 … +1 | 1 |

4. **Divide each weight by the scale and round to the *nearest* whole number.** That whole number is the **code**.
5. **Store** the codes (4 bits each) plus **one scale per block** (16 bits).
6. **When the model runs**, multiply back: weight ≈ code × scale.

Nearest, not down: 2.67 → **3** (floor would give 2), 0.83 → **1** (floor would give 0).

**Worked example** (block of 4): `[0.16, −0.42, 0.05, 0.31]`
Scale = 0.42 ÷ 7 = 0.06 → codes `[3, −7, 1, 5]` → back `[0.18, −0.42, 0.06, 0.30]`. Every error is at most 0.02.

**Per-tensor vs per-group:**
- One scale for a whole layer = **per-tensor**. Cheap, but one outlier spoils millions of weights.
- One scale per small block = **per-group / per-block**. This is what Q4_0 does.

---

## (b) Why outliers hurt

An outlier is one weight much bigger (or more negative) than the others in its block.

- The outlier **does not hurt itself**. It becomes the absolute maximum, so it maps exactly to ±7 and comes back almost perfectly.
- It **hurts every other weight in its block**. It makes the scale large, so the steps between allowed values get coarse, and the small weights get squeezed onto 0 or 1.

Example: `[0.16, 2.0, 0.05, 0.31]` → scale = 2.0 ÷ 7 ≈ 0.29

| Original | ÷ scale | Code | Back | Error |
|---|---|---|---|---|
| 0.16 | 0.56 | 1 | 0.29 | 0.13 |
| 2.0 | 7.0 | 7 | 2.00 | 0 |
| 0.05 | 0.18 | **0** | **0.00** | **lost completely** |
| 0.31 | 1.09 | 1 | 0.29 | 0.02 |

---

## (c) Why Q4_0 costs 4.5 bits per weight

Q4_0 is **one of llama.cpp's** 4-bit formats: blocks of **32 weights**, one 16-bit scale per block.

| | Bits for one block of 32 | Bits per weight |
|---|---|---|
| Original (16-bit) | 32 × 16 = 512 | 16 |
| Q4_0 | 32 × 4 + 16 = **144** | 144 ÷ 32 = **4.5** |
| Block of 128 instead | 128 × 4 + 16 = 528 | 528 ÷ 128 = **4.125** |

- Smaller blocks → **more accurate on average** (less chance an outlier lands in the block), but **more memory** (more scales).
- "More accurate" is only true **on average**. To know for a real model, I have to **measure** quality.
- On my 8 GB Mac: a 7B model in Q4_0 ≈ 7B × 4.5 ÷ 8 ≈ **3.9 GB**, not 3.5 GB. The scales cost real memory.

---

## (d) GPTQ and AWQ

GPTQ and AWQ are separate methods from research papers
(GPTQ: Frantar et al., 2022; AWQ: Lin et al., 2023). Q4_0 is llama.cpp's own simple format.

Both are **smarter versions of the procedure above**. Both run **once, after training** (no retraining),
and both look at a **small sample of real text** (called calibration data) to decide how to quantize.

### GPTQ: fix earlier rounding errors using the weights not yet rounded

- Name: from the paper title, quantization for **GPT**-style models.
- It quantizes a layer's weights **one column at a time**.
- After rounding a column, it **adjusts the columns not yet rounded** so that the layer's output stays close to the original.

Bill analogy: three items cost ₹2.40 each (true total ₹7.20), and I must pay each in whole rupees.
- Round each one separately: 2 + 2 + 2 = **₹6**, off by ₹1.20.
- Carry the error forward: 2.40 → 2 (short by 0.40) → next is 2.40 + 0.40 = 2.80 → 3 (over by 0.20) → next is 2.40 − 0.20 = 2.20 → 2. Total **₹7**, off by only ₹0.20.

GPTQ does this carrying-forward, but decides *how much* to carry to *which* weights using the sample text.

### AWQ (Activation-aware Weight Quantization): protect the important weights

- About **1% of weights matter much more** than the rest: the ones that get **multiplied by large inputs** (activations).
- AWQ finds them using the sample text.
- It **multiplies those weights by a number s before quantizing**, so they use more of the range and get finer steps.
- It **divides the matching inputs by s**, so the layer's result is mathematically unchanged.

Example with my outlier block (scale 0.29): 0.05 alone → code 0 → **lost**.
With s = 4: 0.05 × 4 = 0.20 → 0.20 ÷ 0.29 ≈ 0.7 → code 1 → back 0.29 → ÷ 4 ≈ **0.07**. Error 0.02 instead of 0.05.
(Real AWQ scales a whole input channel at once, not one weight.)

### One line each

- **GPTQ:** round one column at a time and push each rounding error onto the weights not yet rounded.
- **AWQ:** find the weights that see large inputs, scale them up before rounding so they lose less, and scale the inputs down to compensate.

---

## Still to learn

- [ ] How GPTQ decides how much error to carry (it uses the sample text; details later).
- [ ] How AWQ picks the value of s.
- [ ] Measure it myself: Q4_0 vs a 128-block format on one small model (quality, size, speed).
