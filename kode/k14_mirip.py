"""Rekomendasi dengan kemiripan antarpengguna, kemiripan isi, dan faktorisasi matriks pada tabel kecil."""
import numpy as np

nama = ["Ani", "Budi", "Citra", "Dedi"]
produk = ["kopi", "teh", "gula", "buku"]
R = np.array([[5, 4, 0, 1], [4, 5, 4, 1], [1, 2, 1, 5], [5, 5, 5, 0]], float)     # 0 berarti belum dinilai
kos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
print("nilai gula untuk Ani")
S = []
for k in (1, 2, 3):
    m = (R[0] > 0) & (R[k] > 0)
    S.append(kos(R[0, m], R[k, m]))
    print(f"  kemiripan dengan {nama[k]:<6} {S[-1]:.4f}   nilai gula {R[k, 2]:.0f}")
print(f"  taksiran {np.dot(S, R[1:, 2]) / sum(S):.3f}")
ciri = np.array([[1, 0, 1], [1, 0, 1], [0, 0, 1], [0, 1, 0]], float)              # minuman, bacaan, dapur
suka = ((R[0] - R[0][R[0] > 0].mean()) * (R[0] > 0)) @ ciri
print("selera Ani dari isi produk (minuman, bacaan, dapur)", np.round(suka, 3))
for j, p in enumerate(produk):
    print(f"  kecocokan {p:<5} {kos(suka, ciri[j]):7.4f}")
r = np.random.default_rng(0)
P, Q = r.normal(0, 0.1, (4, 2)), r.normal(0, 0.1, (4, 2))
isi = np.argwhere(R > 0)
rata = R[R > 0].mean()
for _ in range(3000):
    for u, i in isi:
        e = R[u, i] - rata - P[u] @ Q[i]
        dp, dq = e * Q[i] - 0.02 * P[u], e * P[u] - 0.02 * Q[i]
        P[u], Q[i] = P[u] + 0.02 * dp, Q[i] + 0.02 * dq
print("faktorisasi matriks, dua faktor")
print(np.round(rata + P @ Q.T, 2))
