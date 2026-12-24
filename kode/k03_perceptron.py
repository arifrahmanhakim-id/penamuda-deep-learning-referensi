"""Aturan belajar perceptron pada fungsi DAN serta XOR, lalu XOR dengan dua neuron tersembunyi."""
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
tangga = lambda z: (z >= 0).astype(int)


def latih(y, putaran=8, eta=0.5):
    w, b = np.zeros(2), 0.0
    for p in range(1, putaran + 1):
        salah = 0
        for x, t in zip(X, y):
            galat = t - tangga(w @ x + b)
            w, b = w + eta * galat * x, b + eta * galat
            salah += abs(galat)
        print(f"  putaran {p}: w = {w}  b = {b:4.1f}  salah {salah}")
        if salah == 0:
            break


print("DAN")
latih([0, 0, 0, 1])
print("XOR")
latih([0, 1, 1, 0])

H = tangga(X @ np.array([[1, 1], [1, 1]]) + [-0.5, -1.5])
print("dua neuron tersembunyi")
for x, h in zip(X, H):
    print(f"  x = {x}  h = {h}  keluaran {tangga(h @ [1, -1] - 0.5)}")
