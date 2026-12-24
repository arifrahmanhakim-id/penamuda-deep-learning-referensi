"""Kecocokan polinomial berderajat makin tinggi pada 10 titik latih, diuji pada 200 titik baru."""
import numpy as np

f = lambda x: np.sin(2 * np.pi * x)
print("derajat   galat latih   galat uji   koefisien terbesar")
xu = np.linspace(0, 1, 200)
for d in (1, 3, 5, 9):
    L, U, K = [], [], []
    for s in range(50):
        r = np.random.default_rng(s)
        x = np.sort(r.random(10))
        y = f(x) + r.normal(0, 0.2, 10)
        k = np.linalg.lstsq(np.vander(x, d + 1), y, rcond=None)[0]
        L.append(np.mean((np.vander(x, d + 1) @ k - y) ** 2) ** 0.5)
        U.append(np.mean((np.vander(xu, d + 1) @ k - f(xu)) ** 2) ** 0.5)
        K.append(abs(k).max())
    print(f"{d:7d} {np.median(L):13.3f} {np.median(U):11.3f} {np.median(K):20.1f}")
