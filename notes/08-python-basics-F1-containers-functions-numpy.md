# Python basics, lesson F1: containers, functions, numpy

Written from my own answers.
Previous: [ML basics A6](07-ml-basics-A6-why-relu.md).
Code: [01: node and loss with loops](../code/01-F1-node-and-loss.py) ·
[02: node and layer with numpy](../code/02-F1-numpy-node-and-layer.py)

Goal: rebuild the A1 node in code, then a whole layer.

---

## The four containers

| Container | Looks like | Ordered? | Can change? | ML example |
|---|---|---|---|---|
| **list** | `[3, -2]` | yes, by index | **yes** (mutable) | weights: they change on every update |
| **tuple** | `(4096, 4096)` | yes, by index | **no** (immutable) | a matrix's shape; one training example `(x, correct)` |
| **dict** | `{"w1": 3, "b1": 0.5}` | read by **name** | yes | all of a model's knobs by name (PyTorch saves models like this) |
| **set** | `{"cat", "dog"}` | no order, no duplicates | yes | unique words (rare in model code) |

**Mutable** = can be changed in place. `weights[0] = 2.84` works; `shape[0] = 10` gives an error.

### Storing training data

```python
data = [(1, 2.1), (2, 3.9), (3, 6.2)]   # list of tuples
```

- **Tuple for one example:** x and its correct answer belong together and must never be changed.
- **List for all examples:** keeps every example, in order.

**Why not a dict?** Dict keys must be unique. Real data has noise, so the same x can appear twice with
different answers, and the second one would silently overwrite the first.
**Dict = look up by name (knobs). List = go through one by one (examples).**

---

## Loops: mean squared error

```python
total = 0
for x, correct in data:        # unpacks each tuple: first pass x = 1, correct = 2.1
    pred = 2 * x
    error = pred - correct
    total = total + error ** 2
loss = total / len(data)       # 0.02, same as Model B in A5
```

| Pass | x | correct | pred | error | error ** 2 | total after |
|---|---|---|---|---|---|---|
| 1 | 1 | 2.1 | 2 | −0.1 | 0.01 | 0.01 |
| 2 | 2 | 3.9 | 4 | 0.1 | 0.01 | 0.02 |
| 3 | 3 | 6.2 | 6 | −0.2 | 0.04 | 0.06 |

loss = 0.06 ÷ 3 = **0.02**. "Squared" is the `** 2`; "mean" is the `/ len(data)`.

`**` means "to the power of". A square is never negative, so the loss can never be negative.

**Why Python printed 0.020000000000000035:** decimals are stored in binary, and 0.1 can't be written exactly in
binary (like 1/3 = 0.333… in decimal), so tiny leftovers appear. Same idea as C1 quantization, much smaller:
a normal Python number has 64 bits; a Q4_0 weight has 4.

---

## Functions: one node

```python
def node(inputs, weights, bias):
    total = 0
    for i in range(len(inputs)):
        total = total + inputs[i] * weights[i]
    total = total + bias               # outside the loop: added once
    return max(0, total)               # ReLU
```

`node([1, 2], [3, -2], 0.5)` → 0 · `node([2, 1], [1, -3], 0.4)` → 0 · `node([1, 2], [3, 1], 0.5)` → **5.5**

The arguments are named and ready to use: in the first call, `inputs = [1, 2]`, `weights = [3, -2]`, `bias = 0.5`.
The sum starts **before** the loop (inside, it would reset on every pass).

**`print(f(...))` prints what `f` returns, not its arguments.** Python runs the call first, the call is
replaced by the returned value, and that value gets printed.

---

## numpy: the whole list at once

```python
import numpy as np
b = np.array([1, 2])
b * 3                     # [3 6]: every number multiplied (a plain list would repeat: [1, 2, 1, 2, 1, 2])
```

numpy runs in fast compiled code instead of one Python step at a time. Arrays print **without commas**.

| Code | Meaning | inputs = [2, 1, 3], weights = [1, −3, 2] |
|---|---|---|
| `inputs * weights` | multiply position by position | `[ 2 -3  6]` |
| `(inputs * weights).sum()` | ... then add up | `5` |
| `inputs @ weights` | **dot product**: the same thing, shorter | `5` |

The whole node in one line:

```python
def node(inputs, weights, bias):
    return max(0, inputs @ weights + bias)
```

`node(inputs, weights, -6)`: 5 → 5 − 6 = −1 → ReLU → **0**

---

## A whole layer: a matrix

Each **row** of W is one node's weights. Every node sees the same inputs.

```python
W = np.array([[1, -3, 2],     # node 1
              [0,  2, 1]])    # node 2
b = np.array([-6, 1])         # one bias per node

np.maximum(0, W @ inputs + b)
```

| Step | Result |
|---|---|
| `W @ inputs`: one dot product **per row** | `[5 5]` |
| `+ b` | `[-1  6]` |
| `np.maximum(0, ...)`: ReLU on **each** number | `[0 6]` |

`np.maximum` works number by number. Plain `max` would just pick the largest.

This is **max(0, xW1 + b1)**, the first half of the Transformer's feed-forward layer (A6).

### `.shape`

`.shape` is a **tuple** giving the size along each direction.

| Array | `.shape` | Read as |
|---|---|---|
| `inputs = np.array([2, 1, 3])` | `(3,)` | 1D: 3 numbers. The comma makes it a one-item tuple. |
| `W` | `(2, 3)` | 2D: 2 rows (nodes) × 3 columns (inputs per node) |

**Shapes must line up for `@`:** a W of shape (2, 3) needs 3 inputs, because every node has one weight per input.
`(2, 3) @ (3,)` gives `(2,)`, one output per node. `(2, 3) @ (4,)` gives `ValueError: ... mismatch`.

Shape errors are the most common error in ML code, so `print(x.shape)` is the first thing to check.

---

## Words

| Word | Meaning |
|---|---|
| mutable / immutable | can / can't be changed in place |
| argument | the value given to a function when it's called |
| return | the value a function hands back; it replaces the call |
| numpy array | a list of numbers that does maths on all of them at once |
| dot product (`@`) | multiply position by position, then add up |
| matrix | a 2D array; for a layer, one row per node |
| shape | a tuple of sizes, e.g. (2, 3) = 2 rows, 3 columns |
