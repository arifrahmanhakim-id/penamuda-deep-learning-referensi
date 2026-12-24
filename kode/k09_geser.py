"""Akurasi jaringan rapat dan jaringan konvolusi ketika citra uji digeser beberapa piksel."""
import torch
from k09_data import muat
from k09_fashion import akurasi, konvolusi, latih, rapat

X, y, U, u = muat(12000, 2000)
R, K = (latih(f, X, y) for f in (rapat, konvolusi))
print("geser (piksel)      0      1      2      3      4")
for nama, net in (("rapat", R), ("konvolusi", K)):
    a = [akurasi(net, torch.roll(U, g, 3), u) for g in range(5)]
    print(f"{nama:<14}" + "".join(f"{v:7.3f}" for v in a))
