"""Menaksir manfaat menambah data dari kurva belajar, lalu memeriksanya."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from k09_data import muat

X, y, U, u = (a.flatten(1).numpy() if a.dim() > 1 else a.numpy() for a in muat(12000, 3000))
N, G = [100, 200, 400, 800, 1600, 6400], []
for n in N:
    g = [1 - LogisticRegression(max_iter=60, C=0.05).fit(X[i], y[i]).score(U, u)
         for i in (np.random.default_rng(s).permutation(12000)[:n] for s in range(3))]
    G.append(np.mean(g))
b, a = np.polyfit(np.log(N[:5]), np.log(G[:5]), 1)       # ln galat = a + b ln n
print(f"rumus dari lima titik pertama   galat = {np.exp(a):.3f} x n^({b:.3f})")
print("contoh   galat terukur   galat menurut rumus")
for n, g in zip(N, G):
    print(f"{n:6d} {g:15.3f} {np.exp(a) * n ** b:21.3f}" + ("   (diramalkan)" if n == 6400 else ""))
print(f"menambah dari 1.600 ke 6.400 contoh menurunkan galat {G[4] - G[5]:.3f}")
