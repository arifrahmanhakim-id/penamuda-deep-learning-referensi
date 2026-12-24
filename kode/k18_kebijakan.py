"""Gradien kebijakan pada tiga pilihan dengan dan tanpa nilai pembanding."""
import numpy as np

IMBALAN = np.array([10.0, 11.0, 12.0])


def jalan(pembanding, benih, langkah=300, laju=0.02):
    r = np.random.default_rng(benih)
    z, b = np.zeros(3), 0.0
    for t in range(1, langkah + 1):
        p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        a = r.choice(3, p=p)
        R = IMBALAN[a] + r.normal()
        g = (np.arange(3) == a) - p                      # turunan ln p(a) terhadap skor
        z += laju * (R - (b if pembanding else 0.0)) * g
        b += (R - b) / t
    p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    return p


for nama, k in (("tanpa pembanding", False), ("dengan pembanding", True)):
    P = np.array([jalan(k, s) for s in range(200)])
    print(f"{nama:<18} peluang terbaik {P[:, 2].mean():.3f}   simpangan {P[:, 2].std():.3f}   terjebak {(P[:, 2] < 0.1).mean():.3f}")
