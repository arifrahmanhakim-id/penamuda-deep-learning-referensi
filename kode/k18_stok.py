"""Mengatur stok gudang, kebijakan terbaik dibandingkan dengan Q-learning dan aturan sederhana."""
import numpy as np

MAKS, G = 20, 0.95
lam = 4
p = np.array([np.exp(-lam) * lam ** k / np.prod(range(1, k + 1), dtype=float) for k in range(16)])
p /= p.sum()                                             # peluang permintaan 0 sampai 15


def hasil(s, a, d):
    ada = s + a
    jual = min(ada, d)
    laba = 10 * jual - 4 * a - 5 * (a > 0) - 0.5 * (ada - jual) - 3 * (d - jual)
    return ada - jual, laba                              # stok baru dan laba hari itu


def terbaik():
    V = np.zeros(MAKS + 1)
    for _ in range(400):
        Q = np.full((MAKS + 1, MAKS + 1), -np.inf)
        for s in range(MAKS + 1):
            for a in range(MAKS - s + 1):
                H = [hasil(s, a, d) for d in range(16)]
                Q[s, a] = sum(q * (l + G * V[t]) for q, (t, l) in zip(p, H))
        if abs(Q.max(1) - V).max() < 1e-6:
            break
        V = Q.max(1)
    return Q.argmax(1)


def belajar(hari, benih):
    r = np.random.default_rng(benih)
    Q, n = np.zeros((MAKS + 1, MAKS + 1)), np.zeros((MAKS + 1, MAKS + 1))
    s = 0
    for t in range(hari):
        a = r.integers(MAKS - s + 1) if r.random() < max(0.05, 1 - 2 * t / hari) else Q[s, :MAKS - s + 1].argmax()
        u, laba = hasil(s, a, r.choice(16, p=p))
        n[s, a] += 1
        Q[s, a] += (laba + G * Q[u, :MAKS - u + 1].max() - Q[s, a]) / n[s, a] ** 0.6
        s = u
    return np.array([Q[s, :MAKS - s + 1].argmax() for s in range(MAKS + 1)])


def nilai(aturan, hari=20000):
    r = np.random.default_rng(123)
    s, total = 0, 0.0
    for d in r.choice(16, hari, p=p):
        s, laba = hasil(s, aturan[s], d)
        total += laba
    return total / hari


if __name__ == "__main__":
    B = terbaik()
    print("pesanan terbaik untuk stok 0 sampai 9:", B[:10].tolist())
    print(f"kebijakan terbaik         laba per hari {nilai(B):.2f}")
    print(f"pesan 4 setiap hari       laba per hari {nilai([min(4, MAKS - s) for s in range(MAKS + 1)]):.2f}")
    print(f"isi sampai 10 bila < 5    laba per hari {nilai([10 - s if s < 5 else 0 for s in range(MAKS + 1)]):.2f}")
    for h in (1000, 10000, 100000):
        v = [nilai(belajar(h, b)) for b in range(3)]
        print(f"Q-learning {h:6d} hari   laba per hari {np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}")
