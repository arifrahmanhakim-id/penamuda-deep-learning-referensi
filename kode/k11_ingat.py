"""Mengingat simbol pertama di antara simbol pengalih, akurasi menurut lama pelatihan."""
import sys, torch
from torch import nn

torch.set_num_threads(1)


def data(n, T, g):
    x = torch.randint(4, 8, (n, T), generator=g)  # simbol pengalih 4 sampai 7
    y = torch.randint(0, 4, (n,), generator=g)           # simbol yang harus diingat
    x[:, 0] = y
    return nn.functional.one_hot(x, 8).float(), y


def coba(sel, T, benih, catat=(300, 600, 1200)):
    g = torch.Generator().manual_seed(benih)
    torch.manual_seed(benih)
    r, k, hasil = sel(8, 24, batch_first=True), nn.Linear(24, 4), []
    if sel is nn.LSTM:
        nn.init.constant_(r.bias_hh_l0[24:48], 3.0)      # gerbang lupa dimulai terbuka
    par = list(r.parameters()) + list(k.parameters())
    opt = torch.optim.Adam(par, 0.005)
    U, u = data(1000, T, torch.Generator().manual_seed(99))
    for i in range(1, catat[-1] + 1):
        x, y = data(32, T, g)
        opt.zero_grad()
        nn.functional.cross_entropy(k(r(x)[0][:, -1]), y).backward()
        nn.utils.clip_grad_norm_(par, 1.0)
        opt.step()
        if i in catat:
            with torch.no_grad():
                hasil.append((k(r(U)[0][:, -1]).argmax(1) == u).float().mean().item())
    return hasil


if __name__ == "__main__":
    print("urutan 40 langkah      benih   300 langkah   600 langkah   1200 langkah")
    for nama, sel in (("RNN", nn.RNN), ("GRU", nn.GRU), ("LSTM", nn.LSTM)):
        for s in range(3):
            print(f"{nama:<22} {s:5d}" + "".join(f"{v:14.3f}" for v in coba(sel, 40, s)))
