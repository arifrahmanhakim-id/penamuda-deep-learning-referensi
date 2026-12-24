"""Keadaan tersembunyi RNN, GRU, dan LSTM satu dimensi yang dihitung selangkah demi selangkah."""
import math

sig = lambda z: 1 / (1 + math.exp(-z))
h = 0.0
print("RNN dengan bobot masukan 1 dan bobot ingatan 0,5")
for t, x in enumerate((1.0, 0.0, 0.0, 0.0), 1):
    h = math.tanh(1.0 * x + 0.5 * h)
    print(f"  langkah {t}  x = {x:.0f}  h = {h:.4f}")
h, c = 0.0, 0.0
print("LSTM dengan gerbang yang bergantung pada masukan")
for t, x in enumerate((1.0, 0.0, 0.0, 0.0), 1):
    lupa, masuk, keluar = sig(4.0), sig(8.0 * x - 4.0), sig(2.0)
    c = lupa * c + masuk * math.tanh(2.0 * x)
    h = keluar * math.tanh(c)
    print(f"  langkah {t}  x = {x:.0f}  lupa = {lupa:.4f}  masuk = {masuk:.4f}  c = {c:.4f}  h = {h:.4f}")
