"""Banyaknya pelanggan untuk uji A/B serta bahaya melihat hasil berulang kali."""
import numpy as np
from scipy.stats import norm


def perlu(p, q, alfa=0.05, daya=0.8):
    z = norm.ppf(1 - alfa / 2) + norm.ppf(daya)
    return int(np.ceil(z ** 2 * (p * (1 - p) + q * (1 - q)) / (p - q) ** 2))


def nilai_p(a, b, n):
    g = (a + b) / (2 * n)
    z = (a - b) / n / np.sqrt(np.maximum(2 * g * (1 - g) / n, 1e-12))
    return 2 * norm.sf(abs(z))


print("berhenti lama   berhenti baru   pelanggan per kelompok")
for p, q in ((0.10, 0.05), (0.10, 0.08), (0.10, 0.09)):
    print(f"{p:13.2f} {q:15.2f} {perlu(p, q):24d}")
n, r = perlu(0.10, 0.08), np.random.default_rng(0)
beda = nilai_p(r.binomial(n, 0.10, 20000), r.binomial(n, 0.08, 20000), n)
print(f"bila perbedaannya nyata, ditemukan pada {(beda < 0.05).mean():.3f} bagian percobaan")
hari = n // 10
A = r.binomial(hari, 0.10, (20000, 10)).cumsum(1)        # kedua kelompok sebenarnya sama
B = r.binomial(hari, 0.10, (20000, 10)).cumsum(1)
P = nilai_p(A, B, hari * np.arange(1, 11))
print(f"tidak ada perbedaan, dilihat sekali di akhir    keliru {(P[:, -1] < 0.05).mean():.3f}")
keliru = (P < 0.05).any(1).mean()
print(f"tidak ada perbedaan, dilihat sepuluh kali       keliru {keliru:.3f}")
