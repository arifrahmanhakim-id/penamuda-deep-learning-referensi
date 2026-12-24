"""Ukuran klasifikasi pada sepuluh produk, pengaruh ambang, dan luas di bawah kurva ROC."""
import numpy as np

skor = np.array([0.95, 0.85, 0.75, 0.65, 0.60, 0.45, 0.35, 0.30, 0.20, 0.10])
cacat = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0, 0])
print("ambang   TP  FP  FN  TN   akurasi  presisi  recall     F1")
for a in (0.3, 0.4, 0.5, 0.7, 0.9):
    t = skor >= a
    TP, FP = (t & (cacat == 1)).sum(), (t & (cacat == 0)).sum()
    FN, TN = 4 - TP, 6 - FP
    p, r = TP / (TP + FP), TP / 4
    print(f"{a:6.1f} {TP:4d}{FP:4d}{FN:4d}{TN:4d} {(TP + TN) / 10:9.3f}{p:9.3f}{r:8.3f}{2 * p * r / (p + r):7.3f}")
menang = (skor[cacat == 1][:, None] > skor[cacat == 0]).sum()
print(f"pasangan yang urutannya benar {menang} dari {4 * 6}, AUC {menang / 24:.4f}")
print("ambang   biaya bila cacat lolos 50 dan pemeriksaan ulang 5")
for a in (0.3, 0.4, 0.5, 0.7, 0.9):
    t = skor >= a
    print(f"{a:6.1f} {50 * (~t & (cacat == 1)).sum() + 5 * (t & (cacat == 0)).sum():7d}")
