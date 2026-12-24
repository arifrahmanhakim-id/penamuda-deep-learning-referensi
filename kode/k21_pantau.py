"""Pemantauan harian, bagian foto yang ragu naik ketika lampu studio meredup."""
import json, torch
from k09_data import muat
from k21_data import foto
from k21_latih import buat

net = buat().eval()
net.load_state_dict(torch.load("../data/mutu.pt", weights_only=True))
ket = json.load(open("../data/mutu.json"))
_, _, U, u = muat(10, 3000)
T, t = foto(U, u, 2)
g = torch.Generator().manual_seed(0)
print("hari   lampu   bagian ragu   dianggap cacat   akurasi   tanda")
acuan = None
for hari, redup in enumerate((0, 0, 0, 0.05, 0.1, 0.2, 0.3), 1):
    i = torch.randperm(len(T), generator=g)[:400]
    x = (T[i] + redup).clamp(0, 1)                       # latar putih menjadi kelabu
    with torch.no_grad():
        y, k = (net(x) / ket["suhu"]).softmax(1).max(1)
    ragu, cacat = (y < ket["batas"]).float().mean().item(), k.float().mean().item()
    acuan = acuan or (ragu, cacat)
    galat = 3 * (acuan[1] * (1 - acuan[1]) / 400) ** 0.5  # tiga simpangan baku
    bahaya = abs(cacat - acuan[1]) > galat or ragu > 2 * acuan[0] + 0.02
    tanda = "PERIKSA" if bahaya else ""
    print(f"{hari:4d} {1 - redup:7.2f} {ragu:13.3f} {cacat:16.3f} {(k == t[i]).float().mean():9.3f}   {tanda}")
