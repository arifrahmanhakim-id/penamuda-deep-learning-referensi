"""Bandit kontekstual yang memilih tawaran menurut ciri pengunjung."""
import numpy as np

W = np.array([[-2.5, 1.5, 0.0], [-2.5, -1.5, 0.5], [-2.0, 0.0, -0.5]])     # bias, umur, waktu untuk tiga tawaran
N, U = 5000, 20
peluang = lambda x: 1 / (1 + np.exp(-(W @ x)))


def jalan(cara, r):
    A, b = np.stack([np.eye(3)] * 3), np.zeros((3, 3))
    n, k = np.ones(3), np.ones(3)
    klik = terbaik = 0
    for _ in range(N):
        x = np.r_[1, r.normal(size=2)]
        p = peluang(x)
        if cara == "acak":
            a = r.integers(3)
        elif cara == "Thompson tanpa ciri":
            a = r.beta(k, n).argmax()
        else:                                                # LinUCB
            B = np.linalg.inv(A)
            a = np.array([B[i] @ b[i] @ x + 0.5 * np.sqrt(x @ B[i] @ x) for i in range(3)]).argmax()
        y = r.random() < p[a]
        A[a] += np.outer(x, x)
        b[a] += y * x
        k[a] += y
        n[a] += 1 - y
        klik += y
        terbaik += a == p.argmax()
    return klik, terbaik / N


print("cara                     klik   tawaran terbaik dipilih")
for c in ("acak", "Thompson tanpa ciri", "LinUCB dengan ciri"):
    h = np.mean([jalan(c, np.random.default_rng(s)) for s in range(U)], 0)
    print(f"{c:<20} {h[0]:8.1f} {h[1]:25.3f}")
x = np.array([1, 1.0, 0.0])
print("peluang klik pengunjung (umur 1, waktu 0)", np.round(peluang(x), 3))
