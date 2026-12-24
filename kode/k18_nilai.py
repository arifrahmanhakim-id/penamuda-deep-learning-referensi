"""Nilai setiap petak pada lorong lima petak, dihitung berulang dengan persamaan Bellman."""
G = 0.9
V = [0.0] * 5                                            # petak 4 adalah tujuan
print("putaran   petak 0   petak 1   petak 2   petak 3")
for k in range(6):
    print(f"{k:7d}" + "".join(f"{v:10.4f}" for v in V[:4]))
    baru = V[:]
    for s in range(4):
        kanan = (1.0 if s + 1 == 4 else 0.0) + G * V[s + 1]
        kiri = G * V[max(s - 1, 0)]
        baru[s] = max(kanan, kiri)
    V = baru
