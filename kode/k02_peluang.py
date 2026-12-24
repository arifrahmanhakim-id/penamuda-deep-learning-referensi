"""Kemungkinan maksimum, entropi silang, dan divergensi KL"""
import numpy as np

rng = np.random.default_rng(0)
print("taksiran rata-rata dan simpangan baku dari sebaran normal (5, 2)")
for n in (10, 100, 1000, 100000):
    x = rng.normal(5, 2, n)
    print(f"  n={n:<7} {x.mean():.3f}  {x.std():.3f}")

p = np.array([0.7, 0.2, 0.1])
print("p", p, " entropi", round(-(p * np.log(p)).sum(), 4))
for nama, q in {"dekat": [0.6, 0.3, 0.1], "jauh": [0.01, 0.39, 0.6]}.items():
    q = np.array(q)
    ce = -(p * np.log(q)).sum()
    kl = (p * np.log(p / q)).sum()
    balik = (q * np.log(q / p)).sum()
    print(f"q {nama:<6} entropi silang {ce:.4f}  KL(p,q) {kl:.4f}  KL(q,p) {balik:.4f}")
