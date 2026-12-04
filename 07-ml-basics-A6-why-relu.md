# ML basics, lesson A6: why ReLU is needed

Written from my own answers.
Previous: [ML basics A5](06-ml-basics-A5-overfitting.md).

---

## ReLU, a reminder

**ReLU** = **Re**ctified **L**inear **U**nit. The rule:

> **ReLU(total) = max(0, total)**: negative → 0, otherwise unchanged.

| Node's total | After ReLU |
|---|---|
| 2.5 | 2.5 |
| 0.7 | 0.7 |
| 0 | 0 |
| −3 | 0 |

It's the **gate** from A1: a node either passes its signal on or switches off.
In A4 we left ReLU out, so every node just did "multiply, then add".

---

## Without ReLU, layers collapse into one node

Two networks, no ReLU:

```
2-layer:  ( x ) ── w1 = 3 ──▶ ( h ) ── w2 = 2 ──▶ ( pred )
                            + bias1 = 0.5       + bias2 = 1

1-node:   ( x ) ── w = 6 ──▶ ( pred )
                            + bias = 2
```

| x | h (2-layer) | pred (2-layer) | pred (1-node) |
|---|---|---|---|
| 2 | 2 × 3 + 0.5 = 6.5 | 6.5 × 2 + 1 = **14** | 2 × 6 + 2 = **14** |
| 0 | 0 × 3 + 0.5 = 0.5 | 0.5 × 2 + 1 = **2** | 0 × 6 + 2 = **2** |

Where 6 and 2 come from: **6 = w1 × w2**, **2 = bias1 × w2 + bias2**.

### Proof, not just observation

Two examples don't prove a rule (my own doubt). Algebra does, for **every** x and **any** knob values:

1. pred = h × w2 + bias2, and h = x × w1 + bias1
2. pred = (x × w1 + bias1) × w2 + bias2
3. pred = x × w1 × w2 + bias1 × w2 + bias2
4. pred = x × **(w1 × w2)** + **(bias1 × w2 + bias2)**: one weight, one bias, so **a single node**

Each layer is "multiply, then add". Doing that twice is still "multiply, then add".
So **10 or 100 layers without ReLU still collapse into one node** (with many nodes per layer too; it's just more bookkeeping).

---

## What "can learn" means

Training adjusts the knobs. The question is: **after training, what shapes of pattern can the network fit?**

**Pattern** = how the correct answer depends on x.

- **Straight-line pattern:** each step in x changes the answer by the **same** amount (x = 1, 2, 3 → 2, 4, 6).
  One node (pred = x × w + b) can fit it: w = 2, b = 0.
- One node is **always** a straight line. Training only changes how steep it is and where it starts.

### A pattern one node can't fit: |x| (distance from 0)

| x | −2 | −1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| correct | 2 | 1 | 0 | 1 | 2 |

The answer goes down, then up: a **V shape**.

- x = 0 → pred = b = 0, so **b = 0**
- x = 1 → pred = w = 1, so **w = 1**
- x = −1 → pred = −1 × 1 + 0 = **−1**, but the correct answer is **1**

The rows **fight each other**: a straight line can go up or down, not both. **No values of w and b fit the V**,
so training can never find them. A 50-layer network without ReLU collapses into one node, so it can't either.

---

## With ReLU, 2 nodes fit the V

```
          ┌── w = 1,  bias 0 ──▶ ( h1 = ReLU(x × 1)  ) ──┐
( x ) ────┤                                            ├──▶ pred = h1 + h2
          └── w = −1, bias 0 ──▶ ( h2 = ReLU(x × −1) ) ──┘
```

| x | h1 = ReLU(x) | h2 = ReLU(−x) | pred | correct |
|---|---|---|---|---|
| −2 | 0 | 2 | **2** | 2 ✓ |
| 1 | 1 | 0 | **1** | 1 ✓ |
| 0 | 0 | 0 | **0** | 0 ✓ |

### Why it works for every x (two cases)

| Case | h1 = ReLU(x) | h2 = ReLU(−x) | h1 + h2 |
|---|---|---|---|
| x ≥ 0 | x | 0 | x = \|x\| ✓ |
| x < 0 | 0 | −x | −x = \|x\| ✓ |

For any x, **exactly one** node is switched on: h1 handles the right side of the V, h2 the left side.

**These knobs were designed by hand**, from the definition of |x|. In real training nobody designs them:
knobs start random and backprop (A4) turns them until the loss is small. The hand-made version only
proves that **good values exist**. Without ReLU they don't exist, so training has nothing to find.

**Each ReLU node adds one bend. Enough nodes → enough bends → almost any curve.**
That's why networks are layers of nodes **with** ReLU.

---

## How row A connects to "Attention Is All You Need"

The paper (Vaswani et al., 2017) introduced the **Transformer**, which every LLM is built on.

| In the paper | Where I learn it |
|---|---|
| Feed-forward layers: max(0, x·W1 + b1)·W2 + b2 | A1 + A6: layers of nodes, and max(0, …) is ReLU, in matrix form |
| Training the whole model (with Adam, an improved gradient descent) | A2–A4: loss, gradient descent, backprop |
| Dropout and label smoothing | A5: extra ways to fight overfitting |
| Tokens, embeddings, attention, softmax, positional encoding | Row B: the paper's own new ideas |

Row A = the **engine** (layers, training). Row B = the **paper's contribution** (attention).

Link to my area: the W1 and W2 matrices of the feed-forward layers hold a large share of an LLM's weights.
They're exactly what quantization (GPTQ, AWQ, Q4_0) compresses.

---

## Row A done

- [x] A1–A3: [nodes, loss, gradient descent](04-ml-basics-A1-A3-nodes-loss-gradient-descent.md)
- [x] A4: [backpropagation](05-ml-basics-A4-backpropagation.md)
- [x] A5: [overfitting](06-ml-basics-A5-overfitting.md)
- [x] A6: why ReLU is needed (this file)
