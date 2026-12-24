"""Nilai Shapley untuk tiga ciri buatan dan untuk satu permohonan pinjaman."""
import itertools, math, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from k14_data import pinjaman


def shapley(v, n):
    """v memetakan himpunan ciri yang diketahui ke keluaran model."""
    H = np.zeros(n)
    for i in range(n):
        lain = [j for j in range(n) if j != i]
        for k in range(n):
            for S in itertools.combinations(lain, k):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                H[i] += w * (v(frozenset(S) | {i}) - v(frozenset(S)))
    return H


if __name__ == "__main__":
    T = {"": 20, "A": 50, "B": 30, "C": 20, "AB": 80, "AC": 50, "BC": 30, "ABC": 80}
    f = lambda S: T["".join("ABC"[i] for i in sorted(S))]
    print("tiga ciri   A, B, C =", shapley(f, 3), "  jumlah", shapley(f, 3).sum())
    A, K, y = pinjaman()
    X = np.hstack([A, K])
    m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, categorical_features=[3, 4], random_state=0).fit(X[:3000], y[:3000])
    latar = X[:200]
    x = X[3000:][m.predict_proba(X[3000:])[:, 1].argmax()]

    def v(S):
        Z = latar.copy()
        Z[:, list(S)] = x[list(S)]      # diisi nilai milik pemohon
        return m.predict_proba(Z)[:, 1].mean()

    h = shapley(v, 5)
    print(f"pemohon    rata-rata model {v(frozenset()):.3f}   taksiran untuk pemohon {v(frozenset(range(5))):.3f}")
    for n, a, b in zip(("penghasilan", "cicilan", "lama bekerja", "kota", "usaha"), x, h):
        print(f"  {n:<13} nilai {a:6.2f}   sumbangan {b:+.3f}")
    print(f"  jumlah sumbangan {h.sum():+.3f}")
