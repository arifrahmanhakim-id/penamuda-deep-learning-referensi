"""Jarak antartitik acak ketika banyaknya dimensi bertambah."""
import numpy as np

r = np.random.default_rng(0)
print("dimensi  terdekat  terjauh  terjauh/terdekat  |kosinus|")
for d in (1, 2, 10, 100, 1000):
    X, p = r.random((1000, d)), r.random((50, d))
    J = np.sqrt(((p[:, None] - X[None]) ** 2).sum(2)) if d < 1000 else np.stack([np.sqrt(((q - X) ** 2).sum(1)) for q in p])
    A, B = r.normal(size=(1000, d)), r.normal(size=(1000, d))
    kos = abs((A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)).mean()
    a, b = J.min(1).mean(), J.max(1).mean()
    print(f"{d:7d} {a:9.4f} {b:8.4f} {np.median(J.max(1) / J.min(1)):17.2f} {kos:10.3f}")
