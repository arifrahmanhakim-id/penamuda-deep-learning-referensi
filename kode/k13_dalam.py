"""Pengaruh banyaknya lapisan GCN, akurasi dan kemiripan ciri antarsimpul."""
import numpy as np, torch
from k13_simpul import coba, graf

print("lapisan   akurasi GCN")
for d in (1, 2, 4, 8, 12):
    print(f"{d:7d} {np.mean([coba('GCN', s, d) for s in range(2)]):13.3f}")
x, A, y = graf(0)
B = A + torch.eye(len(A))
G = B / B.sum(1, keepdim=True)
print("putaran perataan   simpangan antarsimpul")
for i in range(33):
    if i in (0, 1, 2, 4, 8, 16, 32):
        print(f"{i:16d} {x.std(0).mean():14.4f}")
    x = G @ x
