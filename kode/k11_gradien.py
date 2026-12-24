"""Pengaruh masukan lama terhadap keadaan terakhir, diukur lewat gradien sebelum pelatihan."""
import torch
from torch import nn

print("jarak ke belakang         1        10        30        60")
for nama, sel in (("RNN", nn.RNN), ("GRU", nn.GRU), ("LSTM", nn.LSTM), ("LSTM, lupa terbuka", nn.LSTM)):
    J = []
    for s in range(10):
        torch.manual_seed(s)
        r = sel(8, 24, batch_first=True)
        if "terbuka" in nama:
            nn.init.constant_(r.bias_hh_l0[24:48], 3.0)
        x = torch.randn(32, 61, 8, requires_grad=True)
        r(x)[0][:, -1].sum().backward()
        J.append(torch.stack([x.grad[:, 60 - d].norm(dim=1).mean() for d in (1, 10, 30, 60)]))
    print(f"{nama:<18}" + "".join(f"{v:10.0e}" for v in torch.stack(J).mean(0).tolist()))
