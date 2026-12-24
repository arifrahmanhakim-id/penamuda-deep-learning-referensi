"""Pembuat tabel pinjaman dan data penilaian produk rekaan untuk percobaan tabular dan rekomendasi."""
import numpy as np


def pinjaman(n=4000, benih=0):
    r = np.random.default_rng(benih)
    kota = r.integers(0, 30, n)
    usaha = r.integers(0, 12, n)
    pengaruh_kota, pengaruh_usaha = r.normal(0, 0.9, 30), r.normal(0, 0.7, 12)
    penghasilan = r.lognormal(1.6, 0.5, n)                       # juta rupiah per bulan
    cicilan = r.uniform(0.2, 4, n)
    lama = r.integers(0, 120, n)
    beban = cicilan / penghasilan
    z = -3 + 2.5 * (beban > 0.35) + 1.2 * (lama < 12) * (beban > 0.2)
    z += pengaruh_kota[kota] + pengaruh_usaha[usaha]
    macet = r.random(n) < 1 / (1 + np.exp(-z))
    return np.stack([penghasilan, cicilan, lama], 1), np.stack([kota, usaha], 1), macet.astype(int)


def penilaian(pengguna=300, produk=120, benih=0):
    """Setiap pengguna menyukai dua dari enam tema, setiap produk memuat satu tema utama."""
    r = np.random.default_rng(benih)
    tema = r.integers(0, 6, produk)
    P = r.dirichlet(np.full(6, 0.25), pengguna)
    laris = r.gamma(2.0, 1.0, produk)
    baris = []
    for u in range(pengguna):
        bobot = (0.03 + P[u, tema]) * laris
        pilih = r.choice(produk, r.integers(12, 30), replace=False, p=bobot / bobot.sum())
        baris += [(u, i, t) for t, i in enumerate(pilih)]        # t = urutan membeli
    return np.array(baris), tema


if __name__ == "__main__":
    A, K, y = pinjaman()
    print(f"pinjaman {len(y)} baris, macet {y.mean():.3f}")
    print("contoh    penghasilan {:.2f}  cicilan {:.2f}  lama {:.0f} bulan  kota {}  usaha {}  macet {}".format(*A[0], *K[0], y[0]))
    B, tema = penilaian()
    print(f"pembelian {len(B)} baris, 300 pengguna, 120 produk, terisi {len(B) / 36000:.3f}")
