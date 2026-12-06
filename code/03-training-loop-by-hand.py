# Training a 2-layer network (one node per layer, no ReLU) with hand-derived gradients.
# The effects are derived in notes/09-ml-basics-gradient-from-first-principles.md
# Run: python3 code/03-training-loop-by-hand.py

x, y = 1, 4
w1, b1, w2, b2 = 3, 0.5, 2, 1      # set once, before the loop, so the knobs keep what they learn
lr = 0.01

for i in range(20):
    # 1. forward
    h = x * w1 + b1
    pred = h * w2 + b2

    # 2. error
    e = pred - y
    print(i, round(pred, 3), round(e ** 2, 4))    # iteration, pred, loss

    # 3 and 4. gradient = 2 * error * effect (all four before any update: w1 and b1 need the old w2)
    g_w2 = 2 * e * h            # effect of w2 = h
    g_b2 = 2 * e * 1            # effect of b2 = 1
    g_w1 = 2 * e * x * w2       # effect of w1 = x * w2
    g_b1 = 2 * e * w2           # effect of b1 = w2

    # 5. update
    w2 = w2 - lr * g_w2
    b2 = b2 - lr * g_b2
    w1 = w1 - lr * g_w1
    b1 = b1 - lr * g_b1

# pred goes 8 -> 6.39 -> ... -> 4.016 and loss 16 -> 0.0002.
# The steps get smaller because the error gets smaller, so the gradients do too.
