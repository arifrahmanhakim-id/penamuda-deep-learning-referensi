"""Irisan per gabungan, penekanan kotak ganda, dan presisi rata-rata pada kotak deteksi."""
import numpy as np


def iou(a, b):
    l, t = max(a[0], b[0]), max(a[1], b[1])
    r, w = min(a[2], b[2]), min(a[3], b[3])
    iris = max(r - l, 0) * max(w - t, 0)
    luas = lambda k: (k[2] - k[0]) * (k[3] - k[1])
    return iris / (luas(a) + luas(b) - iris)


benar = [(10, 10, 50, 50), (70, 20, 110, 60)]
tebak = [((12, 10, 52, 50), 0.95), ((20, 20, 60, 60), 0.80), ((72, 24, 112, 64), 0.75), ((10, 70, 40, 100), 0.60), ((14, 12, 54, 52), 0.55)]
print("IoU tebakan pertama dengan objek pertama:", round(iou(tebak[0][0], benar[0]), 4))
simpan = []
for kotak, s in sorted(tebak, key=lambda t: -t[1]):
    tumpang = max([iou(kotak, k) for k, _ in simpan], default=0)
    print(f"skor {s:.2f}  tumpang tindih terbesar {tumpang:.3f}  {'dibuang' if tumpang > 0.5 else 'disimpan'}")
    if tumpang <= 0.5:
        simpan.append((kotak, s))
sudah, TP, ap = set(), 0, 0
print("urutan   skor   cocok   presisi   recall")
for i, (kotak, s) in enumerate(simpan, 1):
    j = int(np.argmax([iou(kotak, b) for b in benar]))
    cocok = iou(kotak, benar[j]) >= 0.5 and j not in sudah
    if cocok:
        sudah.add(j)
        TP += 1
        ap += TP / i / len(benar)
    print(f"{i:6d} {s:6.2f}   {'ya   ' if cocok else 'tidak'} {TP / i:9.3f} {TP / len(benar):8.3f}")
print(f"presisi rata-rata {ap:.3f}")
