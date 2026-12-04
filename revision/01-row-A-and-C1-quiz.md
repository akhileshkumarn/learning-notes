# Revision quiz 1: row A (ML basics) and C1 (quantization)

Questions to answer from memory, each followed by the worked answer.
Notes for each lesson: [A1–A3](../notes/04-ml-basics-A1-A3-nodes-loss-gradient-descent.md) ·
[A4](../notes/05-ml-basics-A4-backpropagation.md) · [A5](../notes/06-ml-basics-A5-overfitting.md) ·
[A6](../notes/07-ml-basics-A6-why-relu.md) · [C1](../notes/03-quantization-blocks-gptq-awq.md)

## Key points

1. One node = **one sum, one bias, one ReLU**. Weights are per input; bias and ReLU are per node.
2. error = pred − correct. **Negative → pred too small.**
3. gradient = 2 × error × **effect**, using the error at the current weights.
4. Early stopping = the **lowest validation loss**, not the smallest gap between the two columns.
5. Loss = the average of the **squared** errors.

---

## Q1 (A1): one node

Inputs [1, 2], weights [3, −2], bias 0.5, ReLU. Total? Output?

**Answer:**

1. 1 × 3 = 3, and 2 × (−2) = −4
2. 3 + (−4) = −1
3. + bias: −1 + 0.5 = **−0.5** ← total
4. ReLU: max(0, −0.5) = **0** ← output

**One more:** inputs [2, 1], weights [1, −3], bias 0.4 → total **−0.6**, output **0**

## Q2 (A2): loss

pred = 2 × x. Data: x = 1 → correct 3; x = 2 → correct 3. Errors? Loss? Is each prediction too big or too small?

**Answer:** loss = (1 + 1) ÷ 2 = **1**

| x | pred | correct | error | Prediction is... |
|---|---|---|---|---|
| 1 | 2 | 3 | −1 | **too small** (2 is below 3) |
| 2 | 4 | 3 | +1 | **too big** (4 is above 3) |

## Q3 (A3): gradient descent

pred = w × x, w = 1, one example x = 2, correct 6, learning rate 0.1. Error, gradient and new w?

**Answer:** error **−4**, gradient 2 × (−4 × 2) = **−16**, new w = 1 + 1.6 = **2.6**.
Right direction: the best w is 3 (3 × 2 = 6), and w moved up toward it.

## Q4 (A4): backprop

x = 2 → w1 = 1 → h → w2 = 3 → pred. No biases, no ReLU, correct = 4. The gradient of each weight?

**Answer:**

1. Forward: h = 2, pred = 6, error **+2**
2. Effects (nudge each weight by 0.1): w2: 0.2 ÷ 0.1 = **2**, w1: 0.6 ÷ 0.1 = **6**
3. Gradients: w2: 2 × 2 × 2 = **8**, w1: 2 × 2 × 6 = **24**

The nudge only measures the effect; the gradient uses the real error, +2.
Both gradients are positive (pred too big), so both weights go down; w1 gets more blame because it's more sensitive.

## Q5 (A5): overfitting

| Iteration | Training loss | Validation loss |
|---|---|---|
| 100 | 6.0 | 6.1 |
| 200 | 3.0 | 3.2 |
| 300 | 1.2 | **2.5** |
| 400 | 0.4 | 2.9 |

Where should training stop? What is happening at 100 and at 400? Why not check on the test data?

**Answer:** stop at **300**, where validation loss is **lowest** (2.5). The gap at 200 is smaller, but a small gap isn't the goal;
the best score on unseen data is.

- 100: underfitting. 400: overfitting, memorizing noise.
- Checking the test data again and again slowly tunes the network to it, so it's no longer unseen and the final score lies.

## Q6 (A6): why ReLU

No ReLU: w1 = 2, bias1 = 1, w2 = 3, bias2 = −1. Collapse into one node. Why is ReLU needed?

**Answer:** h = 2x + 1, pred = (2x + 1) × 3 − 1 = **6x + 2** → weight **6**, bias **2**. Done with algebra, so it holds for every x.

**Why ReLU:** without it, layers collapse into one node, which is always a **straight line**, so only straight-line patterns can be fitted.
With ReLU, each node can switch off below 0, which adds a **bend**; enough bends can follow almost any curve.

Example (|x| data, a V shape): the best straight line is flat at 1.2 (tilting helps one side and hurts the other),
loss 0.56. The 2-node ReLU network bends at 0: loss 0.

## Q7 (C1): quantization

4-bit, block [0.6, −1.4, 0.25]. Scale? Codes? What does the first weight come back as?

**Answer:** scale = 1.4 ÷ 7 = **0.2**; codes **3, −7, 1** (0.25 ÷ 0.2 = 1.25 → 1); dequantized 3 × 0.2 = **0.6**, error **0**

Extra: the third weight dequantizes to 1 × 0.2 = 0.2, off by 0.05. That's where rounding costs something.
