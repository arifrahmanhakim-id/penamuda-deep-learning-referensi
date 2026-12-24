"""Rugi regresi terhadap pencilan dan rugi klasifikasi terhadap peluang yang diberikan pada jawaban benar."""
import numpy as np

e = np.array([0.5, 1.0, 3.0, 10.0])
huber = np.where(e <= 1, e ** 2 / 2, e - 0.5)
print("selisih       ", *[f"{v:8.1f}" for v in e])
print("kuadrat       ", *[f"{v:8.2f}" for v in e ** 2])
print("mutlak        ", *[f"{v:8.2f}" for v in e])
print("Huber         ", *[f"{v:8.3f}" for v in huber])
p = np.array([0.99, 0.9, 0.5, 0.1, 0.01])
print("peluang benar ", *[f"{v:8.2f}" for v in p])
print("entropi silang", *[f"{v:8.4f}" for v in -np.log(p)])
d = np.array([2.0, 3.0, 4.0, 5.0, 30.0])              # satu pencilan
g = np.linspace(0, 30, 30001)
h = lambda r: np.where(abs(r) <= 1, r ** 2 / 2, abs(r) - 0.5)
for nama, f in (("kuadrat", np.square), ("mutlak", np.abs), ("Huber", h)):
    c = g[np.argmin([f(d - c).sum() for c in g])]
    print(f"penduga terbaik menurut {nama:<8}: {c:.2f}")
