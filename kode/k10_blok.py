"""Banyaknya parameter dan perkalian pada beberapa blok konvolusi untuk peta 64 kanal berukuran 14 x 14."""
import torch
from torch import nn

C = 64
blok = {
    "satu 5 x 5": [nn.Conv2d(C, C, 5, padding=2)],
    "dua 3 x 3": [nn.Conv2d(C, C, 3, padding=1), nn.Conv2d(C, C, 3, padding=1)],
    "leher botol": [nn.Conv2d(C, 16, 1),
                    nn.Conv2d(16, 16, 3, padding=1), nn.Conv2d(16, C, 1)],
    "satu 3 x 3": [nn.Conv2d(C, C, 3, padding=1)],
    "terpisah": [nn.Conv2d(C, C, 3, padding=1, groups=C), nn.Conv2d(C, C, 1)],
}
print("blok           parameter    perkalian   keluaran")
for nama, isi in blok.items():
    keluar = nn.Sequential(*isi)(torch.zeros(1, C, 14, 14))
    par = sum(p.numel() for m in isi for p in m.parameters())
    kali = sum(m.weight.numel() for m in isi) * 14 * 14
    print(f"{nama:<12} {par:11d} {kali:12d}   {tuple(keluar.shape[1:])}")
