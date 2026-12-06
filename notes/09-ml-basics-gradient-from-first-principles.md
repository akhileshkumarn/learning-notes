# ML basics: where the gradient formula comes from

Written from my own answers.
Previous: [Python basics F1](08-python-basics-F1-containers-functions-numpy.md).
Builds on: [A3](04-ml-basics-A1-A3-nodes-loss-gradient-descent.md) and [A4](05-ml-basics-A4-backpropagation.md).

Until now I used three things without deriving them:

1. Why the gradient is **2 ×** error × effect
2. Why the loss **squares** the error
3. Why the update **subtracts** the gradient

This note derives all three using only the nudge from A4 and some algebra.

---

## Two different measurements

| Measurement | Name | Question it answers |
|---|---|---|
| change in **pred** ÷ change in knob | **effect** (A4) | How much does the guess move when I turn this knob? |
| change in **loss** ÷ change in knob | **gradient** | How much does the loss move when I turn this knob? |

The chain from cause to result:

nudge a knob → pred moves (**effect**) → error moves by the same amount → loss moves (**gradient**)

---

## Step 1: measure the gradient by nudging the loss

pred = w × x, one example: x = 2, correct = 6, w = 1.

| | w | pred | error | loss = error² |
|---|---|---|---|---|
| now | 1 | 2 | −4 | 16 |
| nudge 0.1 | 1.1 | 2.2 | −3.8 | 14.44 |
| nudge 0.01 | 1.01 | 2.02 | −3.98 | 15.8404 |

| Nudge | change in loss | ÷ nudge | Gap from −16 |
|---|---|---|---|
| 0.1 | −1.56 | **−15.6** | 0.4 |
| 0.01 | −0.1596 | **−15.96** | 0.04 |

The formula 2 × error × effect gives 2 × (−4) × 2 = **−16**. A 10× smaller nudge gives a 10× smaller gap,
so the formula is the exact value the nudge measurement approaches.

---

## Step 2: prove it with algebra, for any nudge n

Nudged w = 1 + n.

1. pred = 2 × (1 + n) = 2 + 2n. Pred moved by **2n**, so effect = 2n ÷ n = **2** (= x).
2. error = (2 + 2n) − 6 = **−4 + 2n**
3. new loss = (−4 + 2n)² = (−4)² + **2 × (−4) × (2n)** + (2n)² = 16 − 16n + 4n²
4. change in loss = new − old = −16n + 4n² (the old loss, 16, cancels)
5. ÷ n, piece by piece: **−16 + 4n**

Check: n = 0.1 → −15.6 ✓. n = 0.01 → −15.96 ✓. The algebra predicts both measurements exactly.
The **4n** term is the gap, and it vanishes as the nudge gets tiny. What's left is **−16**.

### Where the 2 comes from

With a = error (−4) and b = how much pred moved (2n):

| Term of (a + b)² | Value | ÷ n |
|---|---|---|
| a² | 16 | cancels: it's the old loss |
| **2ab** | 2 × (−4) × 2n | 2 × (−4) × **(2n ÷ n)** = 2 × error × **effect** = **−16** |
| b² | 4n² | 4n → vanishes for a tiny nudge |

**The 2 is the 2 in (a + b)² = a² + 2ab + b².** It exists because the loss **squares** the error. (gaps 1 and 2)

"2n ÷ n" is how much pred moved divided by how much I nudged, which is exactly the definition of **effect**.
That's how the effect gets into the formula.

---

## Step 3: why subtract the gradient (gap 3)

The gradient tells me two things:

| Part | Meaning | Example: −16 |
|---|---|---|
| **sign** | +: turning the knob up makes the loss **worse**. −: turning it up makes the loss **better**. | −: turn w up |
| **size** | how strongly the loss reacts to this knob | 16: this knob matters a lot right now |

The gradient points the way the loss **rises**. I want the loss to **fall**, so I step the **opposite** way:

**new = old − lr × gradient** → 1 − 0.1 × (−16) = **2.6**: w goes up, toward the best w = 3. ✓

"Blame" is just a nickname for the gradient: a big positive gradient means "turning this knob up hurts a lot",
so it gets moved down a lot.

### Check with new numbers

x = 3, w = 1, correct = 6: pred = 3, error = **−3**, effect = **3**, gradient = 2 × (−3) × 3 = **−18**,
new w = 1 − 0.1 × (−18) = **2.8**.

The best w is 2, so 2.8 **overshoots** (pred 8.4, error +2.4). A bigger x gives a bigger gradient, so
lr = 0.1 takes too big a step here. **The learning rate has to suit the size of the gradients.**

---

## Real training doesn't nudge

Nudging was the **measuring trick** for finding the rules. A real network has billions of knobs; nudging each one
would need billions of forward passes per step. Instead it uses the **shortcuts** derived here and in A4.

---

## Where the four effects come from

They all come from the definition, **effect = change in pred ÷ change in the knob**.

For each knob, replace it with (knob + n), keep the other three frozen, and see how much pred grows.

**The two layer-2 knobs** use pred = h × w2 + b2:

| Nudge | New pred | Change in pred | Effect (÷ n) |
|---|---|---|---|
| w2 → w2 + n | h × (w2 + n) + b2 = h × w2 + **h × n** + b2 | h × n | **h** |
| b2 → b2 + n | h × w2 + b2 + **n** | n | **1** |

**The two layer-1 knobs** don't appear in that equation. They're hidden inside h, so first replace h with (x × w1 + b1):

pred = (x × w1 + b1) × w2 + b2

Multiply out the bracket:

pred = x × w1 × w2 + b1 × w2 + b2

| Nudge | What grows | Change in pred | Effect (÷ n) |
|---|---|---|---|
| w1 → w1 + n | x × (w1 + n) × w2 = x × w1 × w2 + **x × n × w2** | x × n × w2 | **x × w2** |
| b1 → b1 + n | (b1 + n) × w2 = b1 × w2 + **n × w2** | n × w2 | **w2** |

With the A4 numbers (x = 1, h = 3.5, w2 = 2), the effects are 3.5, 1, 2 and 2, the same as by nudging in A4.

In short, **a knob's effect is whatever it gets multiplied by on its way to pred.**

Code that trains the network with these effects: [03-training-loop-by-hand.py](../code/03-training-loop-by-hand.py)

---

## Everything so far, as algebra

1. **Node (A1, A6):** total = x₁w₁ + x₂w₂ + … + b, output = max(0, total)
2. **2-layer network (A4, no ReLU):** h = x·w1 + b1, pred = h·w2 + b2
3. **Loss (A2):** e = pred − y, L = e² (with many examples: L = (e₁² + … + e_N²) ÷ N)
4. **Effect:** E_k = change in pred ÷ change in k

   | Knob | Effect |
   |---|---|
   | w2 | h |
   | b2 | 1 |
   | w1 | x·w2 |
   | b1 | w2 |

5. **Gradient (this note):** G_k = change in L ÷ change in k = **2 · e · E_k**
6. **Update (this note):** k_new = k − lr · G_k
7. **Repeat** 2–6 until L is small.

---

## One iteration, calculated in backprop order

x = 1, w1 = 3, b1 = 0.5, w2 = 2, b2 = 1, y = 4, lr = 0.01

**Forward (left to right):** h = 3.5 → pred = 8 → e = 4 → L = 16

**Backward (right to left):** this is why it's called **back**propagation.

| Step | Where | Signal | Knob gradients |
|---|---|---|---|
| 1 | at pred | 2e = **8** (how much L moves per unit of pred) | — |
| 2 | layer 2 knobs | × what each knob is multiplied by | w2: 8 × h = **28** · b2: 8 × 1 = **8** |
| 3 | back through w2 | signal at h = 8 × w2 = **16** | — |
| 4 | layer 1 knobs | × what each knob is multiplied by | w1: 16 × x = **16** · b1: 16 × 1 = **16** |

Same numbers as in A4, but each layer **reuses** the signal from the layer after it, instead of starting from scratch.
With ReLU, a node that was switched off passes back 0, so its knobs get no blame for that example.

**Update:** w2 = 1.72, b2 = 0.92, w1 = 2.84, b1 = 0.34

**Next forward pass:** h = 3.18 → pred = 6.39 → e = 2.39 → L ≈ **5.71** (down from 16)

---

## Knowledge gap I had

I mixed up **effect** and **gradient**. Effect = how much **pred** moves per nudge.
Gradient = how much the **loss** moves per nudge. The gradient is built from the effect: 2 × error × effect.
