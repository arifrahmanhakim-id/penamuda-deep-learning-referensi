"""Teknik regularisasi pada pengenalan digit dengan 200 contoh latih, 10% label keliru, lima benih."""
import numpy as np, torch
from torch import nn
from k05_pengoptimal import Xl, Xu, yl, yu


def data(benih, n=200, keliru=0.1):
    g = torch.Generator().manual_seed(benih)
    i = torch.randperm(len(Xl), generator=g)
    y = yl[i[:n]].clone()
    m = torch.rand(n, generator=g) < keliru
    y[m] = torch.randint(0, 10, (int(m.sum()),), generator=g)
    return Xl[i[:n]], y, Xl[i[n:n + 300]], yl[i[n:n + 300]]


def geser(x):
    d = torch.randint(-1, 2, (2,))
    return torch.roll(x.view(-1, 8, 8), tuple(d.tolist()), (1, 2)).flatten(1)


def latih(benih, turun=0.0, luruh=0.0, augmentasi=False, henti=False, halus=0.0, langkah=600):
    X, y, Xv, yv = data(benih)
    torch.manual_seed(benih)
    net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(turun), nn.Linear(256, 256), nn.ReLU(), nn.Dropout(turun), nn.Linear(256, 10))
    opt = torch.optim.AdamW(net.parameters(), 0.002, weight_decay=luruh)
    terbaik, simpan = 9.0, None
    for i in range(langkah):
        b = torch.randint(0, len(X), (64,))
        net.train()
        opt.zero_grad()
        nn.functional.cross_entropy(net(geser(X[b]) if augmentasi else X[b]), y[b], label_smoothing=halus).backward()
        opt.step()
        if henti and i % 10 == 0:
            net.eval()
            with torch.no_grad():
                r = nn.functional.cross_entropy(net(Xv), yv).item()
            if r < terbaik:
                terbaik, simpan = r, {k: v.clone() for k, v in net.state_dict().items()}
    if simpan:
        net.load_state_dict(simpan)
    net.eval()
    with torch.no_grad():
        return (net(X).argmax(1) == y).float().mean().item(), (net(Xu).argmax(1) == yu).float().mean().item()


if __name__ == "__main__":
    print("cara                         latih    uji")
    for nama, k in (("tanpa regularisasi", {}), ("peluruhan bobot 1,0", dict(luruh=1.0)), ("dropout 0,5", dict(turun=0.5)), ("penghalusan label 0,1", dict(halus=0.1)),
                    ("penghentian dini", dict(henti=True)), ("augmentasi geser", dict(augmentasi=True)), ("dropout + augmentasi", dict(turun=0.5, augmentasi=True))):
        h = np.array([latih(s, **k) for s in range(5)])
        print(f"{nama:<26} {h[:, 0].mean():6.3f}   {h[:, 1].mean():.3f} ± {h[:, 1].std(ddof=1):.3f}")
