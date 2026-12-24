"""Bias dari label masa lalu, ukuran keadilan, dan beberapa cara menguranginya."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def pelamar(n, benih):
    r = np.random.default_rng(benih)
    B = r.random(n) < 0.4                                # kelompok B 40 persen
    mampu = r.normal(0, 1, n)                            # kemampuan kedua kelompok sama
    tes = mampu + r.normal(0, 0.5, n)
    wilayah = B * 1.5 + r.normal(0, 0.7, n)     # berkaitan dengan kelompok
    layak = mampu > 0
    dulu = mampu - 0.9 * B + r.normal(0, 0.3, n) > 0     # merugikan B
    return np.stack([tes, wilayah], 1), B, layak, dulu


def laporkan(nama, terima, B, layak):
    t = [terima[B == k].mean() for k in (0, 1)]
    s = [terima[(B == k) & layak].mean() for k in (0, 1)]
    print(f"{nama:<28} {t[0]:.3f}  {t[1]:.3f}   {t[1] / t[0]:.2f}     {s[0]:.3f}  {s[1]:.3f}    {(terima == layak).mean():.3f}")


if __name__ == "__main__":
    X, B, layak, dulu = pelamar(20000, 0)
    V, C, benar, _ = pelamar(20000, 1)
    print("                              diterima      rasio   layak diterima   ketepatan")
    print("model                         A      B       B/A     A      B")
    m = LogisticRegression().fit(X, dulu)
    laporkan("label lama, tanpa kelompok", m.predict(V), C, benar)
    k = LogisticRegression().fit(X[:, :1], dulu)
    laporkan("wilayah juga dibuang", k.predict(V[:, :1]), C, benar)
    w = np.ones(len(B))
    for g in (0, 1):
        for h in (0, 1):
            i = (B == g) & (dulu == h)
            w[i] = (B == g).mean() * (dulu == h).mean() / i.mean()
    m = LogisticRegression().fit(X, dulu, sample_weight=w)
    laporkan("contoh dibobot ulang", m.predict(V), C, benar)
    m = LogisticRegression().fit(X, layak)
    laporkan("label diperbaiki", m.predict(V), C, benar)
    print("bobot ulang kelompok B yang dulu diterima", round(w[(B == 1) & (dulu == 1)][0], 3))
