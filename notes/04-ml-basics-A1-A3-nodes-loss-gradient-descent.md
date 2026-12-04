# ML basics, lessons A1–A3: nodes, layers, loss, gradient descent

Written from my own answers.
Related: [quantization revision](03-quantization-blocks-gptq-awq.md).

---

## A1. What a network computes when it runs

### One node

A node receives inputs. Each input comes along a **connection**, and each connection has a **weight**.
The node does two things:

1. **Multiply** each input by its weight, **add them up**, then add the node's **bias**. That's the **total**.
2. Pass the total through an **activation**. The most common one is **ReLU** (Rectified Linear Unit):
   `output = max(0, total)`. Positive totals pass through unchanged; negative totals become 0.

Example: inputs `[2, 1, 3]`, weights `[0.5, −1, 0.2]`, bias `0.1`

- 2×0.5 + 1×(−1) + 3×0.2 = 1 − 1 + 0.6 = 0.6, + 0.1 = **0.7** → ReLU → **0.7**
- Change the second weight to −3: 1 − 3 + 0.6 = −1.4, + 0.1 = **−1.3** → ReLU → **0**

Always add the bias before ReLU: −0.05 alone gives 0, but with the bias it becomes +0.05 and passes through.

**ReLU is a gate:** it lets the node's signal through or switches it off.

### Weights live on connections, not on nodes

Each node has one weight per incoming connection, plus one bias of its own.

### Layer and stacking

```
 Inputs          Layer 1 (2 nodes)           Layer 2 (1 node)
   2  ─┐
   1  ─┼──────▶  Node 1 → 0.7  ──┐
   3  ─┘ ╲                       ├──────▶  Node 3  ──▶  final output
           ╲───▶ Node 2 → 0.1  ──┘
 (every input connects to every node in layer 1)
```

- **Layer** = a group of nodes that all receive **the same inputs**. The designer chooses how many nodes it has.
- **Stacking** = chaining layers: **layer 1's outputs are layer 2's inputs.**
  An LLM is this same picture with dozens of layers and thousands of nodes per layer.
- Node 2 example: weights `[−0.5, 0.4, 0.3]`, bias `−0.2` → −1 + 0.4 + 0.9 = 0.3, − 0.2 = **0.1** → ReLU → **0.1**.
  Layer 1's output is the list `[0.7, 0.1]`.

### Counting weights

**Weights in a layer = number of inputs × number of nodes.**

| | Inputs | Nodes | Weights |
|---|---|---|---|
| Layer 1 | 3 | 2 | 6 |
| Layer 2 | 2 | 1 | 2 |
| **Total** | | | **8** |

Plus 3 biases (one per node) = **11 parameters**. "7B" counts parameters the same way: weights + biases, mostly weights.

**"Activation" has two meanings:** the **rule** (ReLU) and the **values** that come out of nodes (like 0.7).
The "A" in AWQ means the second: the values flowing into a layer.

---

## A2. Training: where the weights come from

Nobody writes the weights by hand. The network **finds** them from examples (inputs + correct answers).

Smallest network: `prediction = w × x` (one weight, no bias, no ReLU).

| x | Correct answer |
|---|---|
| 1 | 2 |
| 2 | 4 |
| 3 | 6 |

**Loss** = one number saying how wrong the network is:

1. **error = prediction − correct answer**
2. Square each error
3. Average the squares. That average is the loss (this is called **mean squared error**).

Squaring removes minus signs (so +3 and −3 can't cancel out) and punishes big mistakes more.

The order matters: correct − prediction would give the same loss, but the opposite **sign**,
and the sign tells the network which direction to move.

| w | Predictions | Errors | Squared | Loss |
|---|---|---|---|---|
| 0.5 | 0.5, 1, 1.5 | −1.5, −3, −4.5 | 2.25, 9, 20.25 | 31.5 ÷ 3 = **10.5** |
| 1.5 | 1.5, 3, 4.5 | −0.5, −1, −1.5 | 0.25, 1, 2.25 | 3.5 ÷ 3 = **1.17** |
| 2.5 | 2.5, 5, 7.5 | +0.5, +1, +1.5 | 0.25, 1, 2.25 | 3.5 ÷ 3 = **1.17** |

- 1.5 and 2.5 are equally far from 2, so they give the same loss. The best w is **2**, where the loss is 0.
- The loss curve is a **valley** (a bowl), lowest in the middle. Training = getting to the bottom of the valley.

**Link to LLMs:** input = the text so far, correct answer = the actual next word, loss = how wrong the guess was.

---

## A3. Gradient descent: which way to move, and how far

- **Negative errors** (predictions too small) → move w **up**.
- **Positive errors** (predictions too big) → move w **down**.

Guessing values (0.5, 1.5, 2.5, ...) can't work for 7 billion weights. Gradient descent computes the move:

1. For each example, multiply **error × input**
2. Average them, multiply by 2 → the **gradient** (the slope of the valley where I am now)
3. **new w = old w − learning rate × gradient**

Why each piece:
- The minus sign in step 3: a negative gradient makes w go **up**.
- Bigger errors give a bigger gradient, so a bigger step.
- × input: examples with bigger inputs were affected more by this weight, so they get more say.
- × 2 comes from squaring: the slope of e² is 2e.
- **Learning rate** (here 0.05): a small number I choose, to keep steps from being too big.

Words: the **gradient** is the number. **Gradient descent** is the whole method of stepping down the valley.

### Worked steps (learning rate 0.05)

- Step 1 from w = 0.5: error × x = −1.5, −6, −13.5 → sum −21 → ÷3 = −7 → ×2 = gradient **−14** → w = 0.5 + 0.7 = **1.2**
- Step 2 from w = 1.2: errors −0.8, −1.6, −2.4 → error × x = −0.8, −3.2, −7.2 → sum −11.2 → ÷3 = −3.73 → ×2 = **−7.47** → w = 1.2 + 0.37 = **1.57**

| Step | w | Distance from 2 | Size of step |
|---|---|---|---|
| start | 0.5 | 1.5 | |
| 1 | 1.2 | 0.8 | 0.70 |
| 2 | 1.57 | 0.43 | 0.37 |
| 3 | 1.77 | 0.23 | 0.20 |
| 4 | 1.88 | 0.12 | 0.11 |
| 5 | 1.94 | 0.06 | 0.06 |
| 6 | 1.97 | 0.03 | 0.03 |

The network found w = 2 **by itself**, without being told the rule.

**Why the steps shrink:** the step is calculated from the errors. Closer to 2, the errors are smaller,
so the gradient is smaller, so the step is smaller. Nothing "decides" to slow down; it happens automatically.

### Learning rate too big

Learning rate 0.25 from w = 0.5: w = 0.5 − 0.25 × (−14) = **4.0**, which is 2 away from the answer (worse than the 1.5 at the start).
The next step lands at about **−0.67** (2.67 away). Each step overshoots further: this is **diverging**.

- too big → overshoots, blows up
- too small → gets there, very slowly
- just right → settles at the bottom

---

## Still to learn

- [x] A4: backpropagation: see [05-ml-basics-A4-backpropagation.md](05-ml-basics-A4-backpropagation.md)
- [x] A5: overfitting, train vs test data: see [06-ml-basics-A5-overfitting.md](06-ml-basics-A5-overfitting.md)
- [x] A6: why ReLU is needed: see [07-ml-basics-A6-why-relu.md](07-ml-basics-A6-why-relu.md)
