"""Melatih pemeriksa mutu, menyetel suhunya, dan menyimpan model beserta keterangannya."""
import json, torch
from torch import nn
from k09_data import muat
from k21_data import foto

torch.set_num_threads(1)


def buat():
    return nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(),
                         nn.MaxPool2d(2), nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.AdaptiveMaxPool2d(1),
                         nn.Flatten(), nn.Linear(48, 2))


if __name__ == "__main__":
    X, y, U, u = muat(12000, 3000)
    A, a = foto(X[:10500], y[:10500])
    V, v = foto(X[10500:], y[10500:], 1)
    T, t = foto(U, u, 2)
    torch.manual_seed(0)
    net = buat()
    N = 700
    opt = torch.optim.AdamW(net.parameters(), 0.004, weight_decay=0.01)
    jad = torch.optim.lr_scheduler.OneCycleLR(opt, 0.008, N)
    for _ in range(N):
        b = torch.randint(0, len(A), (64,))
        opt.zero_grad()
        nn.functional.cross_entropy(net(A[b]), a[b]).backward()
        opt.step()
        jad.step()
    net.eval()
    with torch.no_grad():
        z, w = net(V), net(T)
        rugi = lambda s: nn.functional.cross_entropy(z / s, v).item()
        suhu = min((k / 10 for k in range(5, 41)), key=rugi)
        benar = w.argmax(1) == t
        print(f"foto uji {len(T)}   akurasi {benar.float().mean():.3f}   suhu {suhu}")
        print(f"cacat yang ditemukan {benar[t == 1].float().mean():.3f}   barang baik yang lolos {benar[t == 0].float().mean():.3f}")
    torch.save(net.state_dict(), "../data/mutu.pt")
    json.dump({"versi": "1.0", "suhu": suhu, "batas": 0.9, "akurasi_uji": round(benar.float().mean().item(), 3)}, open("../data/mutu.json", "w"))
