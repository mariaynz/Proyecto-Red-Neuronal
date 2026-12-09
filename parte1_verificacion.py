"""
parte1_verificacion.py
Verifica la red [2, 2, 2] contra los cálculos a mano y entrena el ejemplo.
Requiere: numpy, matplotlib, red_neuronal.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from red_neuronal import RedNeuronal

# ---------------- Datos del enunciado ----------------
SEMILLA = 0            # No afecta: los pesos se cargan a mano
TASA = 0.5
EPOCAS_LARGO = 10000   # Entrenamiento largo (registrar en el reporte)

X = np.array([[0.05, 0.10]])
Y = np.array([[0.01, 0.99]])
W1 = np.array([[0.15, 0.20], [0.25, 0.30]])
B1 = 0.35
W2 = np.array([[0.40, 0.45], [0.50, 0.55]])
B2 = 0.60

# ---------------- Valores calculados a mano ----------------
MANO = {
    "out_h1": 0.59326999, "out_h2": 0.59688438,
    "out_o1": 0.75136507, "out_o2": 0.77292847,
    "E_total": 0.29837111,
    "dE/dw5": 0.08216704, "dE/dw6": 0.08266763,
    "dE/dw7": -0.02260254, "dE/dw8": -0.02274024,
    "dE/dw1": 0.00043857, "dE/dw2": 0.00087714,
    "dE/dw3": 0.00049771, "dE/dw4": 0.00099543,
    "w1_nuevo": 0.14978072, "w2_nuevo": 0.19956143,
    "w3_nuevo": 0.24975114, "w4_nuevo": 0.29950229,
    "w5_nuevo": 0.35891648, "w6_nuevo": 0.40866619,
    "w7_nuevo": 0.51130127, "w8_nuevo": 0.56137012,
    # Vector de sesgos independientes por neurona 
    "b1_h1_n": 0.34561432, "b1_h2_n": 0.34502287,
    "b2_o1_n": 0.53075072, "b2_o2_n": 0.61904912,
}


def sig(z):
    return 1 / (1 + np.exp(-z))


def referencia():
    """Cálculo independiente para comparar."""
    x, t = X[0], Y[0]
    h = sig(W1 @ x + B1)
    o = sig(W2 @ h + B2)
    d2 = (o - t) * o * (1 - o)
    d1 = (W2.T @ d2) * h * (1 - h)
    return h, o, np.outer(d2, h), np.outer(d1, x), d2, d1


def crear_red():
    red = RedNeuronal([2, 2, 2], semilla=SEMILLA)
    b1_vec = np.array([[B1, B1]])
    b2_vec = np.array([[B2, B2]])
    # Se transponen W1 y W2 para coincidir con la multiplicación a @ W
    red.set_parametros([W1.T, W2.T], [b1_vec, b2_vec])
    return red


def comparar(nombre, mano, prog, tol=1e-6):
    ok = abs(mano - prog) < tol
    print(f"{nombre:10s} mano={mano: .8f}  programa={prog: .8f}  {'OK' if ok else '<<< NO COINCIDE'}")
    return ok


# ---------------- 1) Forward y pérdida ----------------
print("=== Forward y pérdida ===")
red = crear_red()
salida = red.predecir(X).flatten()
comparar("out_o1", MANO["out_o1"], salida[0])
comparar("out_o2", MANO["out_o2"], salida[1])
E = red.calcular_perdida(Y, red.predecir(X))
comparar("E_total", MANO["E_total"], E)

# ---------------- 2) Una iteración con RedNeuronal: gradientes y pesos ----------------
print("\n=== 1 iteración con RedNeuronal ===")
red = crear_red()
E_antes, gW, gb = red.paso_entrenamiento(X, Y, TASA)   # gradientes calculados por el programa
E_despues = red.calcular_perdida(Y, red.predecir(X))

# Transponemos de vuelta para comparar con los índices del enunciado
G1, G2 = gW[0].T, gW[1].T
Wn1, Wn2 = red.pesos[0].T, red.pesos[1].T
bn1, bn2 = red.sesgos[0][0], red.sesgos[1][0]

print("-- Gradientes (programa vs. mano) --")
comparar("dE/dw5", MANO["dE/dw5"], G2[0, 0]); comparar("dE/dw6", MANO["dE/dw6"], G2[0, 1])
comparar("dE/dw7", MANO["dE/dw7"], G2[1, 0]); comparar("dE/dw8", MANO["dE/dw8"], G2[1, 1])
comparar("dE/dw1", MANO["dE/dw1"], G1[0, 0]); comparar("dE/dw2", MANO["dE/dw2"], G1[0, 1])
comparar("dE/dw3", MANO["dE/dw3"], G1[1, 0]); comparar("dE/dw4", MANO["dE/dw4"], G1[1, 1])

print("-- Pesos y sesgos actualizados (programa vs. mano) --")
comparar("w1_nuevo", MANO["w1_nuevo"], Wn1[0, 0]); comparar("w2_nuevo", MANO["w2_nuevo"], Wn1[0, 1])
comparar("w3_nuevo", MANO["w3_nuevo"], Wn1[1, 0]); comparar("w4_nuevo", MANO["w4_nuevo"], Wn1[1, 1])
comparar("w5_nuevo", MANO["w5_nuevo"], Wn2[0, 0]); comparar("w6_nuevo", MANO["w6_nuevo"], Wn2[0, 1])
comparar("w7_nuevo", MANO["w7_nuevo"], Wn2[1, 0]); comparar("w8_nuevo", MANO["w8_nuevo"], Wn2[1, 1])
comparar("b1_h1_n", MANO["b1_h1_n"], bn1[0]);      comparar("b1_h2_n", MANO["b1_h2_n"], bn1[1])
comparar("b2_o1_n", MANO["b2_o1_n"], bn2[0]);      comparar("b2_o2_n", MANO["b2_o2_n"], bn2[1])

print(f"-- Pérdida antes de actualizar:   E = {E_antes:.8f}")
print(f"-- Pérdida después de actualizar: E = {E_despues:.8f}")

# ---------------- 3) Chequeo numérico del gradiente ----------------
print("\n=== Chequeo por diferencias finitas de dE/dw5 ===")
def perdida_con_w5(delta):
    W2m = W2.copy()
    W2m[0, 0] += delta
    hh = sig(W1 @ X[0] + B1)
    oo = sig(W2m @ hh + B2)
    return 0.5 * np.sum((oo - Y[0]) ** 2)

eps = 1e-5
num = (perdida_con_w5(eps) - perdida_con_w5(-eps)) / (2 * eps)
comparar("dE/dw5", MANO["dE/dw5"], num, tol=1e-6)

# ---------------- 4) Entrenamiento largo y gráfica ----------------
print(f"\n=== Entrenamiento: semilla={SEMILLA}, tasa={TASA}, epocas={EPOCAS_LARGO} ===")
red = crear_red()
perdidas = red.entrenar(X, Y, lr=TASA, epocas=EPOCAS_LARGO)

final = red.predecir(X).flatten()
print(f"Predicción final: o1={final[0]:.6f} (objetivo 0.01), o2={final[1]:.6f} (objetivo 0.99)")
print(f"Pérdida final: {perdidas[-1]:.3e}")

os.makedirs("figuras", exist_ok=True)
plt.figure(figsize=(6, 4))
plt.plot(perdidas)
plt.yscale("log")
plt.xlabel("Época")
plt.ylabel("Pérdida E (escala log)")
plt.title("Parte 1: pérdida de la red [2, 2, 2]")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figuras/perdida_parte1.png", dpi=200)
print("Gráfica guardada en figuras/perdida_parte1.png")