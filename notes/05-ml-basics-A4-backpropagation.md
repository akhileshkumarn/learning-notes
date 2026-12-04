# ML basics, lesson A4: backpropagation

Written from my own answers.
Previous: [ML basics A1–A3](04-ml-basics-A1-A3-nodes-loss-gradient-descent.md).

In A3 there was **one** weight, and it touched the prediction directly.
In a real network, weights sit in **layers**, one behind another. A4 answers:
**how does each weight in a multi-layer network get its own gradient?**

---

## The network (one node per layer, to keep it small)

```
   input            layer 1                 layer 2
  ( x ) ───── w1 ─────▶ ( h ) ───── w2 ─────▶ ( pred )
                      + bias1               + bias2
```

### Words

| Word | Plain meaning |
|---|---|
| **input (x)** | The number we feed in. Training never changes it. |
| **weight (w1, w2)** | A knob on a line. Training changes it. |
| **bias** | A fixed extra number the node adds. It is also a knob. |
| **node** | A circle that does one sum: input × weight + bias |
| **h** | The answer of the middle node ("hidden": neither input nor final output) |
| **pred (prediction)** | The answer of the last node: the model's final guess |
| **layer** | A line, its weight, and the node it feeds into |
| **forward pass** | Layer 1, then layer 2, left to right. Each layer's answer is the next layer's input. |
| **error** | pred − correct answer. Negative: guess too small, knobs go up. Positive: guess too big, knobs go down. |
| **nudge** | Increase a weight by a tiny amount (here 0.1) to see what happens |
| **effect** | How much pred moves when I nudge a weight: change in pred ÷ change in weight |
| **gradient** | How much to blame a weight: 2 × error × effect |
| **update** | new weight = old weight − learning rate × gradient |
| **iteration** | One full pass through the 5 stages below |
| **backpropagation** | Working out the effects starting at the error and going **backwards** (right to left) |

---

## One iteration = 5 stages

| Stage | The question | It needs |
|---|---|---|
| 1. Forward pass | What does the model predict with the current weights? | x and the weights |
| 2. Error | How wrong, and in which direction? | pred (from 1) |
| 3. Effect | If I nudge this weight, how much does pred move? | values from the forward pass |
| 4. Gradient | How much should I blame this weight? | error (from 2) × effect (from 3) |
| 5. Update | Move the weight a small step against the blame | gradient (from 4) |

Then go back to stage 1 with the new weights. **Repeat until the error is close to 0.**

---

## Finding the effect by nudging

Network: x = 1, w1 = 3, bias1 = 0.5, w2 = 2, bias2 = 1, correct answer = 4.

Forward pass:
- h = 1 × 3 + 0.5 = **3.5**
- pred = 3.5 × 2 + 1 = **8**
- error = 8 − 4 = **+4** → guess too big → weights go **down**

**Nudge w2** from 2 to 2.1:
- pred = 3.5 × 2.1 + 1 = 8.35 → changed by 0.35 → effect = 0.35 ÷ 0.1 = **3.5**

**Nudge w1** from 3 to 3.1 (w2 back to 2):
- h = 1 × 3.1 + 0.5 = 3.6 → pred = 3.6 × 2 + 1 = 8.2 → changed by 0.2 → effect = 0.2 ÷ 0.1 = **2**

Why only 0.2? w1's extra 0.1 went into h, then got **multiplied by w2 = 2** on its way to pred.

### Shortcuts (no nudging needed)

| Weight | Effect | Why |
|---|---|---|
| w2 (next to the output) | **= h**, the value coming into its line | 3.5 |
| w1 (further back) | **= x × w2** | 1 × 2 = 2 |

**Backpropagation in one line:** a weight further back has its change multiplied by **every later weight**
on the way to the output. So start at the error and multiply backwards.

> Caveat: a weight further back does **not** always have a bigger effect. It depends on the later weights.
> If w2 were 0.5, w1's effect would be 1 × 0.5 = 0.5: smaller, not bigger.

### What "effect of w2" means

**"Effect of w2"** = turn **only w2**, keep everything else frozen, and watch pred.
The **name** says which knob I turn. The **number** says what that turn gets multiplied by on its way to pred.

- Effect of w2 = h: we change w2, not w1. w1 only matters because it already decided h in the forward pass.
- Effect of w1 = x × w2: we change w1, not w2. w2 is just the line w1's change has to travel through.

**A knob's effect is never made of itself.** It is made of the other numbers its change passes through.

### Experiment: what if w2 were 3?

Effect = **change in pred ÷ change in knob**, comparing two setups that differ in **one** knob only.

| Case | w1 | w2 | h | pred | What changed | Effect |
|---|---|---|---|---|---|---|
| A: original | 3 | 2 | 3.5 | 8 | — | — |
| B: turn w2, 2 → 3 | 3 | **3** | 3.5 | 11.5 | pred +3.5 (vs A) for w2 +1 | **3.5** (= h) |
| C: then turn w1, 3 → 3.1 | **3.1** | 3 | 3.6 | 11.8 | pred +0.3 (vs **B**) for w1 +0.1 | **3** (= x × w2) |

- w2's effect stayed 3.5 even though w2 changed, because h didn't change.
- w1's effect went 2 → 3, because its change now passes through a bigger w2.
- Comparing errors also works (error 4 → 7.5 is also +3.5), but only **error with error**.

---

## Finishing the bias example: one full iteration (learning rate 0.01)

Same network: x = 1, w1 = 3, bias1 = 0.5, w2 = 2, bias2 = 1, correct answer = 4 → pred = 8, error = **+4**.

The gradients here are much bigger than in the no-bias example, so the learning rate is **0.01** (smaller steps, to avoid overshooting).

### Weights

| Knob | Effect | Gradient = 2 × error × effect | Update |
|---|---|---|---|
| w2 | 3.5 | 2 × 4 × 3.5 = **28** | 2 − 0.01 × 28 = **1.72** |
| w1 | 2 | 2 × 4 × 2 = **16** | 3 − 0.01 × 16 = **2.84** |

Both gradients are positive (guess too big), so both weights go **down**. w2 gets more blame because it is more sensitive.

The nudge is only a measuring trick to find the effect; then the knob goes back.
**The gradient always uses the error at the real, current weights** (+4 here).

### Biases are knobs too

**Nudge bias2** from 1 to 1.1: pred = 3.5 × 2 + 1.1 = 8.1 → changed by 0.1 → effect = **1**.
bias2 is added straight into pred, so nothing multiplies it. A bias in the last node always has effect 1.

**Nudge bias1** from 0.5 to 0.6: h = 3.6 → pred = 3.6 × 2 + 1 = 8.2 → changed by 0.2 → effect = **2**.
bias1's change goes straight into h, then gets multiplied by w2 on the next line. Effect of bias1 = **w2**.

| Knob | Its change gets multiplied by... | Effect |
|---|---|---|
| w2 | h | 3.5 |
| bias2 | nothing (added straight to pred) | 1 |
| w1 | x, then w2 | 1 × 2 = 2 |
| bias1 | nothing in its own node, then w2 | 2 |

**A bias behaves like a weight whose input is always 1.** (Here w1 and bias1 have the same effect because x = 1.)

| Knob | Gradient | Update |
|---|---|---|
| bias2 | 2 × 4 × 1 = **8** | 1 − 0.08 = **0.92** |
| bias1 | 2 × 4 × 2 = **16** | 0.5 − 0.16 = **0.34** |

### All four knobs updated together

| Knob | Before | After |
|---|---|---|
| w1 | 3 | 2.84 |
| bias1 | 0.5 | 0.34 |
| w2 | 2 | 1.72 |
| bias2 | 1 | 0.92 |

New forward pass: h = 1 × 2.84 + 0.34 = **3.18** → pred = 3.18 × 1.72 + 0.92 = **6.39** → error = **+2.39**

| Updated | Error after one iteration |
|---|---|
| nothing (start) | +4 |
| weights only (h = 3.34, pred = 6.74) | +2.74 |
| weights **and** biases | **+2.39** |

Every knob helps a little, so a real iteration updates **all** of them.

---

## Two full iterations (no biases, learning rate 0.05)

x = 1, start with w1 = 1, w2 = 2, correct answer = 4.

| Stage | Iteration 1 | Iteration 2 |
|---|---|---|
| Start weights | w1 = 1, w2 = 2 | w1 = 1.4, w2 = 2.2 |
| 1. Forward | h = 1 × 1 = 1, pred = 1 × 2 = **2** | h = 1 × 1.4 = 1.4, pred = 1.4 × 2.2 = **3.08** |
| 2. Error | 2 − 4 = **−2** (too small → go up) | 3.08 − 4 = **−0.92** (closer) |
| 3. Effect | w2: h = 1 · w1: x × w2 = 2 | w2: h = 1.4 · w1: x × w2 = 2.2 |
| 4. Gradient | w2: 2 × (−2) × 1 = **−4** · w1: 2 × (−2) × 2 = **−8** | w2: ≈ −2.58 · w1: ≈ −4.05 |
| 5. Update | w2: 2 − 0.05 × (−4) = **2.2** · w1: 1 − 0.05 × (−8) = **1.4** | w2 ≈ **2.33** · w1 ≈ **1.60** |
| Next pred | 3.08 | 1.60 × 2.33 ≈ **3.73** |

What this shows:
- **The error shrinks:** −2 → −0.92 → about −0.27. That is training.
- **Effects are recalculated every iteration**, because they are built from the current weights.
  w1's effect went 2 → 2.2 because w2 changed to 2.2. w2's effect went 1 → 1.4 because h = 1 × 1.4.
- **Steps get smaller** as the error gets smaller (w1: +0.4, then +0.2), same as in A3.
- The backward pass **reuses** numbers from the forward pass (h), so the forward pass always comes first.

**Each weight has its own effect, so its own gradient, so its own update.**

### Link to A3

In A3 the formula was 2 × average(error × input). With one example there is nothing to average, and for
a single weight touching the output, its effect **is** the input coming into its line.
So A3's formula is the same idea: **gradient = 2 × error × effect**.

---

## Still to learn

- [x] Finish the bias example: gradients and updates for every weight and bias
- [x] A5: overfitting, train vs test data: see [06-ml-basics-A5-overfitting.md](06-ml-basics-A5-overfitting.md)
- [x] A6: why ReLU is needed: see [07-ml-basics-A6-why-relu.md](07-ml-basics-A6-why-relu.md)
