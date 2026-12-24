"""Galat turunan numerik menurut lebar langkah dan ketelitian bilangan"""
import numpy as np

f, turunan = np.sin, np.cos
print("langkah    maju, 64 bit   tengah, 64 bit   tengah, 32 bit")
for p in range(1, 13, 1):
    baris = f"1e-{p:02d}   "
    for tipe, tengah in ((np.float64, False), (np.float64, True), (np.float32, True)):
        x, h = tipe(1), tipe(10.0 ** -p)
        d = (f(x + h) - f(x - h)) / (2 * h) if tengah else (f(x + h) - f(x)) / h
        baris += f"{abs(float(d) - turunan(1.0)):>13.1e}   "
    print(baris.rstrip())
