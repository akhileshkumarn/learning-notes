# F1: Python basics. One node (A1) and mean squared error (A2), written with plain loops.
# Run: python3 code/01-F1-node-and-loss.py


# One node: multiply each input by its weight, add them up, add the bias once, then ReLU.
def node(inputs, weights, bias):
    total = 0
    for i in range(len(inputs)):
        total = total + inputs[i] * weights[i]
    total = total + bias
    return max(0, total)


print(node([1, 2], [3, -2], 0.5))   # total -0.5 -> ReLU -> 0
print(node([2, 1], [1, -3], 0.4))   # total -0.6 -> ReLU -> 0
print(node([1, 2], [3, 1], 0.5))    # total  5.5 -> ReLU -> 5.5


# Training loss of Model B (pred = 2 * x) from A5.
# One example = a tuple (x, correct): it belongs together and should never change.
# All examples = a list: keeps every example in order (a dict would drop repeated x values).
data = [(1, 2.1), (2, 3.9), (3, 6.2)]
w = 2

total = 0
for x, correct in data:
    pred = w * x
    error = pred - correct
    total = total + error ** 2      # ** 2 = squared, not times 2

loss = total / len(data)            # mean squared error
print(loss)                         # about 0.02
