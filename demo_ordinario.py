"""
demo_ordinario.py
Script listo para la demostración
Solo modificar la ZONA DE CONFIGURACIÓN y ejecutar : python demo_ordinario.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from red_neuronal import RedNeuronal

# ==============================================================================
# ZONA DE CONFIGURACIÓN (ÚNICA PARTE A MODIFICAR EN VIVO)
# ==============================================================================
# 1. Arquitectura: [n_entradas, oculta_1, ..., n_salidas]
ARQUITECTURA = [3, 4, 2]

# 2. Hiperparámetros
SEMILLA = 42
TASA_APRENDIZAJE = 0.5
EPOCAS = 3000

# 3. ¿Escalar datos automáticamente?
#    Pon True si los datos de salida NO están entre 0 y 1.
ESCALAR = False

# 4. Fuente de datos: pon USAR_CSV = True si te dan un archivo .csv
USAR_CSV = False
RUTA_CSV = "datos_demo.csv"
COLS_ENTRADA = ["x1", "x2", "x3"]   # Nombres de columnas de entrada en el CSV
COLS_SALIDA = ["y1", "y2"]          # Nombres de columnas de salida en el CSV

# 5. Datos manuales (se usan cuando USAR_CSV = False)
X_MANUAL = np.array([
    [0.1, 0.2, 0.3],
    [0.8, 0.1, 0.5],
    [0.4, 0.9, 0.2],
    [0.9, 0.8, 0.7],
], dtype=float)

Y_MANUAL = np.array([
    [0.2, 0.8],
    [0.9, 0.1],
    [0.5, 0.5],
    [0.1, 0.9],
], dtype=float)
# ==============================================================================


def cargar_datos():
    if USAR_CSV:
        df = pd.read_csv(RUTA_CSV)
        X = df[COLS_ENTRADA].to_numpy(dtype=float)
        Y = df[COLS_SALIDA].to_numpy(dtype=float)
    else:
        X, Y = X_MANUAL, Y_MANUAL
    return np.atleast_2d(X), np.atleast_2d(Y)


def escalar_minmax(matriz, rango=(0.0, 1.0)):
    min_v = matriz.min(axis=0, keepdims=True)
    max_v = matriz.max(axis=0, keepdims=True)
    den = np.where(max_v - min_v == 0, 1.0, max_v - min_v)
    a, b = rango
    escalada = a + (matriz - min_v) * (b - a) / den
    return escalada, (min_v, max_v, a, b)


def desescalar_minmax(matriz_esc, params):
    min_v, max_v, a, b = params
    den = np.where(max_v - min_v == 0, 1.0, max_v - min_v)
    return min_v + (matriz_esc - a) * den / (b - a)


def main():
    X, Y = cargar_datos()

    # Validación rápida de dimensiones contra ARQUITECTURA
    if ARQUITECTURA[0] != X.shape[1] or ARQUITECTURA[-1] != Y.shape[1]:
        raise ValueError(
            f"Dimensiones no coinciden: X tiene {X.shape[1]} entradas y Y tiene {Y.shape[1]} salidas, "
            f"pero ARQUITECTURA es {ARQUITECTURA}."
        )

    if ESCALAR:
        X_ent, _ = escalar_minmax(X, rango=(0.0, 1.0))
        Y_ent, params_y = escalar_minmax(Y, rango=(0.1, 0.9))
    else:
        X_ent, Y_ent = X, Y

    print(f"=== DEMO EN VIVO | Arquitectura: {ARQUITECTURA} ===")
    print(f"Ejemplos: {X.shape[0]} | Entradas: {X.shape[1]} | Salidas: {Y.shape[1]}")
    print(f"Semilla: {SEMILLA} | LR: {TASA_APRENDIZAJE} | Épocas: {EPOCAS} | Escalar: {ESCALAR}\n")

    red = RedNeuronal(ARQUITECTURA, semilla=SEMILLA)
    historial = red.entrenar(X_ent, Y_ent, lr=TASA_APRENDIZAJE, epocas=EPOCAS)

    pred_ent = red.predecir(X_ent)
    pred_final = desescalar_minmax(pred_ent, params_y) if ESCALAR else pred_ent

    mae = np.mean(np.abs(Y - pred_final))
    print(f"Pérdida inicial: {historial[0]:.6f}")
    print(f"Pérdida final:   {historial[-1]:.6f}")
    print(f"MAE final:       {mae:.6f}\n")

    print("Comparación (primeros 10 ejemplos):")
    for i in range(min(10, len(Y))):
        real_str = np.array2string(Y[i], precision=4, suppress_small=True)
        pred_str = np.array2string(pred_final[i], precision=4, suppress_small=True)
        print(f"  Ej {i + 1:2d} | Real: {real_str}  ->  Predicción: {pred_str}")

    # Gráfica de pérdida en vivo
    plt.figure(figsize=(6, 4))
    plt.plot(historial)
    plt.xlabel("Época")
    plt.ylabel("Pérdida")
    plt.title(f"Curva de pérdida - Arquitectura {ARQUITECTURA}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()