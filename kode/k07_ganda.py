"""Penurunan ganda pada regresi dengan ciri ReLU acak, 100 contoh latih, median 20 benih."""
import numpy as np

print("ciri   galat latih   galat uji")
for p in (10, 30, 60, 90, 100, 110, 150, 300, 1000, 3000):
    L, U = [], []
    for s in range(20):
        r = np.random.default_rng(s)
        w = r.normal(size=20)
        X, Xu = r.normal(size=(100, 20)), r.normal(size=(500, 20))
        W = r.normal(size=(20, p))
        A, B = np.maximum(X @ W, 0) / p ** 0.5, np.maximum(Xu @ W, 0) / p ** 0.5
        t = lambda x: x @ w / 20 ** 0.5
        y = t(X) + r.normal(0, 0.3, 100)
        k = np.linalg.pinv(A) @ y
        L.append(np.mean((A @ k - y) ** 2) ** 0.5)
        U.append(np.mean((B @ k - t(Xu)) ** 2) ** 0.5)
    print(f"{p:4d} {np.median(L):13.3f} {np.median(U):11.3f}")
