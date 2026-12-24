"""GAN pada delapan gugus, mutu dan keragaman menurut lama pelatihan untuk tiga benih."""
import torch
from torch import nn
from k17_data import nilai, titik

torch.set_num_threads(1)
bce = nn.functional.binary_cross_entropy_with_logits


def jaringan(a, b):
    return nn.Sequential(nn.Linear(a, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, b))


def latih(benih, langkah=4000, giliran=1):
    torch.manual_seed(benih)
    G, D = jaringan(8, 2), jaringan(2, 1)
    oG = torch.optim.Adam(G.parameters(), 0.0005, betas=(0.5, 0.9))
    oD = torch.optim.Adam(D.parameters(), 0.0005, betas=(0.5, 0.9))
    catat = []
    for i in range(1, langkah + 1):
        asli, palsu = titik(128), G(torch.randn(128, 8))
        rD = (bce(D(asli), torch.ones(128, 1))
              + bce(D(palsu.detach()), torch.zeros(128, 1)))
        oD.zero_grad()
        rD.backward()
        oD.step()
        for _ in range(giliran):        # giliran pembuat pada setiap langkah
            rG = bce(D(G(torch.randn(128, 8))), torch.ones(128, 1))
            oG.zero_grad()
            rG.backward()
            oG.step()
        if i in (500, 2000, 4000):
            with torch.no_grad():
                catat.append((*nilai(G(torch.randn(2000, 8))), rD.item(), rG.item()))
    return catat


if __name__ == "__main__":
    print("giliran pembuat 1 kali\nbenih  langkah   dekat gugus   gugus terwakili   rugi pemeriksa   rugi pembuat")
    for s in range(3):
        for i, (a, b, c, d) in zip((500, 2000, 4000), latih(s)):
            print(f"{s:5d} {i:8d} {a:13.3f} {b:17d} {c:16.3f} {d:14.3f}")
    print("giliran pembuat 10 kali, setelah 500 langkah")
    for s in range(3):
        a, b, *_ = latih(s, 500, 10)[0]
        print(f"{s:5d}   dekat gugus {a:.3f}   gugus terwakili {b}")
