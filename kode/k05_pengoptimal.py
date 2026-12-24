"""Empat pengoptimal pada citra digit dengan berbagai laju belajar, tiga benih."""
import numpy as np, torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(1)
d = load_digits()
Xl, Xu, yl, yu = [torch.tensor(a) for a in train_test_split(d.data / 16, d.target, test_size=0.3, random_state=0, stratify=d.target)]
Xl, Xu = Xl.float(), Xu.float()
O = torch.optim
pilihan = {"SGD": lambda p, a: O.SGD(p, a), "SGD + momentum": lambda p, a: O.SGD(p, a, momentum=0.9),
           "RMSProp": lambda p, a: O.RMSprop(p, a), "Adam": lambda p, a: O.Adam(p, a)}


def latih(buat, laju, benih, putaran=8, kelompok=64):
    torch.manual_seed(benih)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = buat(net.parameters(), laju)
    for _ in range(putaran):
        for i in torch.randperm(len(Xl)).split(kelompok):
            opt.zero_grad()
            nn.functional.cross_entropy(net(Xl[i]), yl[i]).backward()
            opt.step()
    with torch.no_grad():
        return (net(Xu).argmax(1) == yu).float().mean().item()


if __name__ == "__main__":
    L = (0.0001, 0.001, 0.01, 0.1, 1.0)
    print("akurasi uji setelah 8 putaran, rata-rata tiga benih")
    print(f"{'laju belajar':<16}" + "".join(f"{a:>9}" for a in L))
    for nama, f in pilihan.items():
        print(f"{nama:<16}" + "".join(f"{np.mean([latih(f, a, s) for s in range(3)]):9.3f}" for a in L))
    print("ukuran kelompok, SGD + momentum, laju 0,05")
    for k in (8, 32, 128, 512):
        print(f"  {k:4d}   langkah per putaran {-(-len(Xl) // k):4d}   akurasi {np.mean([latih(pilihan['SGD + momentum'], 0.05, s, kelompok=k) for s in range(3)]):.3f}")
