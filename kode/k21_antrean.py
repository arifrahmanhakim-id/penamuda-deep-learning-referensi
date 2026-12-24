"""Mengirim foto yang meragukan ke petugas, dan mengukur biaya menurut batas keyakinan."""
import json, torch
from k09_data import muat
from k21_data import foto
from k21_latih import buat

net = buat().eval()
net.load_state_dict(torch.load("../data/mutu.pt", weights_only=True))
ket = json.load(open("../data/mutu.json"))
_, _, U, u = muat(10, 3000)
T, t = foto(U, u, 2)
with torch.no_grad():
    p = (net(T) / ket["suhu"]).softmax(1)
yakin, tebak = p.max(1)
print("Biaya (ribu rupiah): cacat lolos 50, barang baik dibuang 20, petugas 2")
print("batas   otomatis   ketepatan otomatis   cacat lolos   baik dibuang   biaya per foto")
n = len(t)
for b in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01):
    a = yakin >= b
    lolos = ((tebak == 0) & (t == 1) & a).sum().item()
    buang = ((tebak == 1) & (t == 0) & a).sum().item()
    tepat = (tebak == t)[a].float().mean().item() if a.any() else float("nan")
    biaya = (50 * lolos + 20 * buang + 2 * (n - a.sum().item())) / n
    print(f"{b:5.2f} {a.float().mean():10.3f} {tepat:20.3f} {lolos:13d} {buang:14d} {biaya:16.2f}")
