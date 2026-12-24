"""Penurunan gradien pada satu parameter dengan laju belajar berbeda, lalu momentum pada lembah sempit."""
import numpy as np

x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 5.0, 6.0, 6.0])
rugi = lambda t: np.mean((t * x - y) ** 2)
turunan = lambda t: np.mean(2 * (t * x - y) * x)
print("langkah   laju 0,01   laju 0,05   laju 0,13   laju 0,14")
T = [0.0] * 4
for i in range(21):
    if i in (0, 1, 2, 5, 10, 20):
        print(f"{i:7d}" + "".join(f"{t:12.4f}" for t in T))
    T = [t - a * turunan(t) for t, a in zip(T, (0.01, 0.05, 0.13, 0.14))]

print("banyaknya langkah sampai f < 0,001 pada f = (w1^2 + k w2^2)/2")
for k in (10, 100, 1000):
    hasil = []
    for mu in (0.0, 0.9):
        w, v, i = np.array([1.0, 1.0]), np.zeros(2), 0
        while (w[0] ** 2 + k * w[1] ** 2) / 2 > 1e-3:
            v = mu * v + w * [1, k]
            w = w - 1 / k * v
            i += 1
        hasil.append(i)
    print(f"  k = {k:4d}   tanpa momentum {hasil[0]:5d}   momentum 0,9 {hasil[1]:4d}")
