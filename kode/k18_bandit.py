"""Memilih satu dari lima spanduk dengan empat strategi, rata-rata 200 ulangan."""
import numpy as np

P = np.array([0.04, 0.05, 0.06, 0.08, 0.12])             # peluang spanduk diklik
N, U = 5000, 200


def jalan(strategi, r):
    n, k = np.zeros(5), np.zeros(5)                      # banyaknya tampil dan klik
    rugi = 0.0
    for t in range(N):
        if strategi == "acak":
            a = r.integers(5)
        elif strategi == "serakah":
            a = t if t < 5 else np.argmax(k / n)
        elif strategi == "epsilon 0,1":
            a = r.integers(5) if t < 5 or r.random() < 0.1 else np.argmax(k / np.maximum(n, 1))
        else:                                            # Thompson
            a = np.argmax(r.beta(1 + k, 1 + n - k))
        n[a] += 1
        k[a] += r.random() < P[a]
        rugi += P.max() - P[a]
    return k.sum(), n[4] / N, rugi


print("strategi         klik   bagian spanduk terbaik   klik yang hilang")
for s in ("acak", "serakah", "epsilon 0,1", "Thompson"):
    h = np.mean([jalan(s, np.random.default_rng(i)) for i in range(U)], axis=0)
    print(f"{s:<13} {h[0]:7.1f} {h[1]:24.3f} {h[2]:18.1f}")
