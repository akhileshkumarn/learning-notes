# F1: numpy. The same node as 01, then a whole layer, with no loops.
# Run: python3 code/02-F1-numpy-node-and-layer.py
import numpy as np


# One node: dot product (inputs @ weights), plus the bias, then ReLU.
def node(inputs, weights, bias):
    return max(0, inputs @ weights + bias)


inputs = np.array([2, 1, 3])
weights = np.array([1, -3, 2])
print(inputs * weights)                 # [ 2 -3  6]  position by position
print(inputs @ weights)                 # 5           dot product = multiply pairs, then add
print(node(inputs, weights, -6))        # 5 - 6 = -1 -> ReLU -> 0


# One layer: 2 nodes, 3 inputs each. Each ROW of W is one node's weights.
W = np.array([[1, -3, 2],               # node 1
              [0,  2, 1]])              # node 2
b = np.array([-6, 1])                   # one bias per node

print(W.shape)                          # (2, 3) -> 2 nodes, 3 inputs each
print(inputs.shape)                     # (3,)   -> 1D: just 3 numbers
print(W @ inputs)                       # [5 5]  one dot product per row
print(W @ inputs + b)                   # [-1  6]
print(np.maximum(0, W @ inputs + b))    # [0 6]  ReLU on every number
