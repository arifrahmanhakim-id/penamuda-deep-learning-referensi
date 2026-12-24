"""Pembuat ulasan pendek berbahasa Indonesia yang kata tidak membalik arti kata sesudahnya."""
import random

BENDA = "barang kemasan pengiriman pelayanan kualitas ukuran warna bahan".split()
SIFAT = {1: "bagus cepat rapi awet ramah sesuai memuaskan rapat".split(),
         -1: "jelek lambat rusak kotor kasar mengecewakan lecet palsu".split()}


def buat(n, benih):
    r, hasil = random.Random(benih), []
    while len(hasil) < n:
        nilai, frasa = 0, []
        for _ in range(r.choice([1, 2])):
            arah, tidak = r.choice([1, -1]), r.random() < 0.4
            nilai += -arah if tidak else arah
            awalan = r.choice(["", "sangat ", "cukup "])
            frasa.append(awalan + "tidak " * tidak + r.choice(SIFAT[arah]))
        if nilai:                                        # ulasan campuran dibuang
            hasil.append((r.choice(BENDA) + " " + " dan ".join(frasa), int(nilai > 0)))
    return hasil


if __name__ == "__main__":
    for teks, label in buat(6, 0):
        print(label, teks)
