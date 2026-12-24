"""Jaringan Q yang belajar menyeimbangkan tongkat di atas kereta, dengan dan tanpa ingatan serta jaringan sasaran."""
import math, random, numpy as np, torch
from collections import deque
from torch import nn

torch.set_num_threads(1)


def gerak(s, a):
    """Satu langkah 0,02 detik; keadaan berisi letak, kecepatan, sudut, dan kecepatan sudut."""
    x, v, o, w = s
    f = 10.0 if a else -10.0
    c, n = math.cos(o), math.sin(o)
    t = (f + 0.05 * w * w * n) / 1.1
    pw = (9.8 * n - c * t) / (0.5 * (4 / 3 - 0.1 * c * c / 1.1))
    pv = t - 0.05 * pw * c / 1.1
    s = (x + 0.02 * v, v + 0.02 * pv, o + 0.02 * w, w + 0.02 * pw)
    return s, abs(s[0]) > 2.4 or abs(s[2]) > 0.2095


def latih(benih, lengkap, episode=220):
    random.seed(benih), torch.manual_seed(benih)
    Q = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    S = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    S.load_state_dict(Q.state_dict())
    opt = torch.optim.Adam(Q.parameters(), 0.001)
    ingat, lama, n = deque(maxlen=10000), [], 0
    for e in range(episode):
        s, usai, k = tuple(random.uniform(-0.05, 0.05) for _ in range(4)), False, 0
        while not usai and k < 300:
            eps = max(0.03, 1 - n / 2500)
            with torch.no_grad():
                a = random.randrange(2) if random.random() < eps else Q(torch.tensor(s)).argmax().item()
            u, usai = gerak(s, a)
            ingat.append((s, a, 0.0 if usai else 1.0, u, usai))
            s, k, n = u, k + 1, n + 1
            if len(ingat) < 500 or (lengkap and n % 2):
                continue
            B = random.sample(ingat, 64) if lengkap else [ingat[-1]]
            x, a_, r, y, z = (torch.tensor(np.array(v, dtype=np.float32)) for v in zip(*B))
            with torch.no_grad():
                sasaran = r + 0.98 * (1 - z) * (S if lengkap else Q)(y).max(1).values
            q = Q(x).gather(1, a_.long()[:, None])[:, 0]
            opt.zero_grad()
            nn.functional.smooth_l1_loss(q, sasaran).backward()
            opt.step()
            if n % 200 == 0:
                S.load_state_dict(Q.state_dict())
        lama.append(k)
    return lama


if __name__ == "__main__":
    print("rata-rata lama bertahan (paling lama 300 langkah)")
    print("susunan                     benih   episode 1-50   101-150   171-220")
    for nama, l in (("tanpa ingatan dan sasaran", False), ("dengan keduanya", True)):
        for b in range(2):
            h = latih(b, l)
            print(f"{nama:<27} {b:5d} {np.mean(h[:50]):14.1f} {np.mean(h[100:150]):9.1f} {np.mean(h[170:]):9.1f}")
