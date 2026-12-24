"""Q-learning pada petak 4 x 4 dengan lubang, dan pengaruh bagian penjelajahan."""
import numpy as np

PETA = ["M...", ".L.L", "...L", "L..T"]                   # M mulai, L lubang, T tujuan
GERAK = [(-1, 0), (1, 0), (0, -1), (0, 1)]
PANAH = "^v<>"


def langkah(s, a, r=None):
    b, k = divmod(s, 4)
    if r is not None and r.random() < 0.1:               # lantai licin, arah kadang meleset
        a = r.integers(4)
    b, k = min(max(b + GERAK[a][0], 0), 3), min(max(k + GERAK[a][1], 0), 3)
    c = PETA[b][k]
    return 4 * b + k, float(c == "T"), c in "LT"


def latih(eps, benih, episode=1500, laju=0.2, gamma=0.95):
    r, Q = np.random.default_rng(benih), np.zeros((16, 4))
    for _ in range(episode):
        s, usai, n = 0, False, 0
        while not usai and n < 100:
            seri = np.flatnonzero(Q[s] == Q[s].max())
            a = r.integers(4) if r.random() < eps else r.choice(seri)
            t, imbalan, usai = langkah(s, a, r)
            sasaran = imbalan + (0 if usai else gamma * Q[t].max())
            Q[s, a] += laju * (sasaran - Q[s, a])
            s, n = t, n + 1
    return Q


def uji(Q, r, ulang=500):
    berhasil = 0
    for _ in range(ulang):
        s, usai, n = 0, False, 0
        while not usai and n < 100:
            s, imbalan, usai = langkah(s, Q[s].argmax(), r)
            n += 1
        berhasil += imbalan
    return berhasil / ulang


if __name__ == "__main__":
    for eps in (0.01, 0.1, 0.3):
        print(f"penjelajahan {eps:4.2f}   berhasil {np.mean([uji(latih(eps, s), np.random.default_rng(99)) for s in range(5)]):.3f}")
    Q = latih(0.1, 0)
    print("arah yang dipilih")
    for b in range(4):
        print("  " + " ".join(PANAH[Q[4 * b + k].argmax()] if PETA[b][k] in "M." else PETA[b][k] for k in range(4)))
