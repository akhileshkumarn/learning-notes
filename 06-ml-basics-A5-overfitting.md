# ML basics, lesson A5: overfitting, and train vs test data

Written from my own answers.
Previous: [ML basics A4](05-ml-basics-A4-backpropagation.md).

The question: **did the network learn the pattern, or did it just memorize the examples?**

---

## The GATE version

Two students prepare with the same 100 previous-year questions (PYQs):

| | How they prepare | Score on the PYQs | Real exam (new questions) |
|---|---|---|---|
| Student A | Memorizes each answer ("Q37 → C") | **100%** | worse |
| Student B | Learns the concepts | 90% | **better** |

Looking only at the PYQ score, I'd wrongly pick A. **A perfect score on the examples you practised on doesn't prove you learned anything.**

## The same idea in ML words

| GATE | ML word | Meaning |
|---|---|---|
| The PYQs | **training data** | Examples the network learns from (forward pass + backprop + update) |
| The real exam | **test data** | New examples kept hidden, used once at the very end |
| Score on PYQs | **training loss** | How wrong it is on the examples it trained on |
| Score on the real exam | **test loss** | How wrong it is on examples it has never seen |
| Student A | **overfitting** | Low training loss, high test loss |
| Student B | **generalizing** | Good on both: it learned the pattern |

**Rule:** judge a network by its loss on **unseen** data, never by its training loss alone.

---

## With numbers

Real data always has **noise**: random wobble (measurement errors, typos, luck).
The hidden true pattern here is y = 2x, but the data sits a little above and below that line.

| | x | correct answer |
|---|---|---|
| Training | 1 | 2.1 |
| Training | 2 | 3.9 |
| Training | 3 | 6.2 |
| **Test** | 4 | 8.1 |

**Which value is "correct"?** Always the value **in the data**. The true pattern (y = 2x) is something
**nobody knows** in real life; the network only ever sees the data.

- **Model A (memorizer):** a lookup table: 1 → 2.1, 2 → 3.9, 3 → 6.2, anything else → 0
- **Model B (pattern):** pred = 2 × x

| | Training loss | Test loss |
|---|---|---|
| Model A | **0** (every training answer exact) | (0 − 8.1)² = **65.61** |
| Model B | (0.01 + 0.01 + 0.04) ÷ 3 = **0.02** | (8 − 8.1)² = **0.01** |

Training loss alone would pick A. Test loss shows B is far better.

Training loss uses the training rows only. **The test data must never touch training**
(like seeing the real exam questions beforehand).

**What Model A memorized besides the pattern: the noise** (2.1 instead of 2).
**Overfitting = memorizing the noise along with the pattern.** Noise is random and never repeats on new data,
so memorizing it only hurts on the test.

---

## Why a network memorizes: knobs vs data

| | Knobs | Training examples | What happens |
|---|---|---|---|
| Model B | 1 | 3 | Can't hit all 3 exactly, so it finds the line through the middle: the pattern |
| A big network | 1,000 | 3 | Enough freedom to hit every point exactly, noise included: a lookup table |

**Too many knobs for too little data → memorizing becomes easy → overfitting.**
That's why LLMs (billions of knobs) are trained on **trillions of words**.

---

## Catching overfitting while training

**Validation data** = a second hidden set for regular checks during training.
The **test** data is saved for one final check at the very end (checking it again and again would slowly tune things to it: a leak).

**Why does validation loss change if the validation data never changes?**
The data stays the same; the **model** changes. At each checkpoint, run **only the forward pass** on the
validation inputs (no backprop, no update) with the current knobs, and compare with the fixed correct answers.
Different knobs → different preds → different loss. It's checked only at checkpoints, not on every iteration.
(Like giving the same mock test every week: the test doesn't change, the student does.)

| Iteration | Training loss | Validation loss |
|---|---|---|
| 100 | 4.0 | 4.2 |
| 200 | 2.0 | 2.3 |
| 300 | 1.0 | 1.5 |
| 400 | 0.5 | **1.4** ← lowest |
| 500 | 0.2 | 1.9 |
| 600 | 0.05 | 2.8 |

- **Stop at 400**, because validation loss is **lowest** there (not because it "balances" the two numbers).
  This is **early stopping**. In practice you save a copy of the knobs at each check and keep the best one.
- **After 400:** training loss keeps falling but validation loss rises. The network stopped learning the
  **pattern** and started **memorizing** the **noise**: overfitting.
- **At 100:** both losses are high. The network hasn't learned the pattern yet: **underfitting**.

---

## Summary

| Word | Meaning |
|---|---|
| training data | Examples the network learns from |
| validation data | Hidden set for checks during training: forward pass only, never learned from |
| test data | Hidden set for one final check at the very end |
| noise | Random wobble in real data, never repeats on new data |
| overfitting | Memorizing the noise: training loss low, validation loss rising |
| underfitting | Hasn't learned the pattern yet: both losses high |
| early stopping | Keep the knobs from where validation loss was lowest |

**Ways to avoid overfitting (so far):**
1. More data
2. Fewer knobs for the amount of data
3. Early stopping

---

## Still to learn

- [x] A6: why ReLU is needed: see [07-ml-basics-A6-why-relu.md](07-ml-basics-A6-why-relu.md)
