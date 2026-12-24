"""Penjelasan setempat dengan garis lurus di sekitar satu titik."""
import numpy as np

f = lambda a, b: 1 / (1 + np.exp(-(a * a - 2 * b)))      # model yang hendak dijelaskan
r = np.random.default_rng(0)
print("titik          lebar   pengaruh a   pengaruh b   kecocokan")
for t in ((1.0, 0.5), (-1.0, -0.5)):
    for lebar in (0.1, 1.0):
        Z = np.array(t) + r.normal(0, lebar, (5000, 2))
        w = np.exp(-((Z - t) ** 2).sum(1) / (2 * lebar ** 2))
        X = np.c_[np.ones(5000), Z - t]
        y = f(*Z.T)
        k = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
        sisa = (w * (y - X @ k) ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()
        print(f"({t[0]:4.1f}; {t[1]:4.1f}) {lebar:7.1f} {k[1]:12.3f} {k[2]:12.3f} {1 - sisa:11.3f}")
