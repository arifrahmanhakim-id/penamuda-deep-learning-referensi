"""Hampiran berperingkat rendah pada citra digit dengan SVD"""
import numpy as np
from sklearn.datasets import load_digits

X = load_digits().data
X = X - X.mean(0)
U, s, Vt = np.linalg.svd(X, full_matrices=False)
total = (s ** 2).sum()
print("peringkat  ragam terjelaskan  galat relatif  bilangan tersimpan")
for r in (1, 2, 5, 10, 20, 40):
    H = (U[:, :r] * s[:r]) @ Vt[:r]
    galat = np.linalg.norm(X - H) / np.linalg.norm(X)
    print(f"{r:>9}  {(s[:r] ** 2).sum() / total:>17.3f}  {galat:>13.3f}  {r * sum(X.shape) / X.size:>18.1%}")
