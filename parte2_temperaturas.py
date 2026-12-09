"""Parte 2: Predicción de temperaturas Fahrenheit a Celsius.

Este archivo prepara y valida los datos sin depender todavía de
red_neuronal.py. La integración de los modelos se añadirá después.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 


# ============================================================
# 1. CARGA DEL ARCHIVO CSV
# ============================================================

RUTA_CSV = Path(__file__).with_name("temperaturas_fahrenheit_celsius.csv")


def cargar_datos(ruta=RUTA_CSV):
    """Carga el CSV y comprueba que tenga las columnas necesarias."""
    datos = pd.read_csv(ruta)

    columnas_necesarias = [
        "fahrenheit",
        "celsius_exacto",
        "celsius_con_ruido",
        "conjunto",
    ]

    faltantes = [col for col in columnas_necesarias if col not in datos.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas en el CSV: {faltantes}")

    if datos[columnas_necesarias].isnull().any().any():
        raise ValueError("El CSV contiene valores vacíos en las columnas necesarias.")

    return datos


# ============================================================
# 2. SEPARACIÓN DE ENTRENAMIENTO Y VALIDACIÓN
# ============================================================

def separar_datos(datos):
    """Respeta la columna 'conjunto'; no realiza una división aleatoria."""
    entrenamiento = datos[
        datos["conjunto"].str.strip().str.lower() == "entrenamiento"
    ].copy()
    validacion = datos[
        datos["conjunto"].str.strip().str.lower() == "validacion"
    ].copy()

    if len(entrenamiento) != 102 or len(validacion) != 25:
        raise ValueError(
            "Se esperaban 102 filas de entrenamiento y 25 de validación. "
            f"Se encontraron {len(entrenamiento)} y {len(validacion)}."
        )

    # Todas las entradas y salidas se convierten en arreglos 2D.
    X_train = entrenamiento[["fahrenheit"]].to_numpy(dtype=float)
    X_val = validacion[["fahrenheit"]].to_numpy(dtype=float)

    y_exacto_train = entrenamiento[["celsius_exacto"]].to_numpy(dtype=float)
    y_ruido_train = entrenamiento[["celsius_con_ruido"]].to_numpy(dtype=float)

    # Para evaluar, la referencia de validación siempre será Celsius exacto.
    y_exacto_val = validacion[["celsius_exacto"]].to_numpy(dtype=float)
    y_ruido_val = validacion[["celsius_con_ruido"]].to_numpy(dtype=float)

    return (
        X_train, X_val,
        y_exacto_train, y_ruido_train,
        y_exacto_val, y_ruido_val,
    )


# ============================================================
# 3. FUNCIONES DE ESCALAMIENTO Y DESESCALAMIENTO
# ============================================================

def obtener_limites_entrada(X_train):
    """Obtiene mínimo y máximo de Fahrenheit usando solo entrenamiento."""
    minimo = float(np.min(X_train))
    maximo = float(np.max(X_train))
    return minimo, maximo


def escalar_entrada(X, minimo, maximo):
    """Escala Fahrenheit al intervalo [0, 1]."""
    if maximo == minimo:
        raise ValueError("No se puede escalar: el mínimo y máximo son iguales.")
    return (X - minimo) / (maximo - minimo)


def obtener_limites_salida(y_exacto_train, y_ruido_train):
    """Obtiene límites comunes para ambas columnas de Celsius en entrenamiento."""
    minimo = float(min(np.min(y_exacto_train), np.min(y_ruido_train)))
    maximo = float(max(np.max(y_exacto_train), np.max(y_ruido_train)))
    return minimo, maximo


def escalar_salida(y, minimo, maximo):
    """Escala Celsius al intervalo [0.1, 0.9]."""
    if maximo == minimo:
        raise ValueError("No se puede escalar: el mínimo y máximo son iguales.")
    return 0.1 + 0.8 * (y - minimo) / (maximo - minimo)


def desescalar_salida(y_escalado, minimo, maximo):
    """Regresa una salida escalada al valor original en grados Celsius."""
    return minimo + ((y_escalado - 0.1) / 0.8) * (maximo - minimo)


# ============================================================
# 4. MÉTRICA DE EVALUACIÓN
# ============================================================

def calcular_mae(y_real, y_predicho):
    """Calcula el error absoluto medio en °C."""
    y_real = np.asarray(y_real, dtype=float)
    y_predicho = np.asarray(y_predicho, dtype=float)

    if y_real.shape != y_predicho.shape:
        raise ValueError(
            f"Las dimensiones no coinciden: real {y_real.shape}, "
            f"predicción {y_predicho.shape}."
        )

    return float(np.mean(np.abs(y_real - y_predicho)))


def evaluar_modelo(modelo, X_val_esc, y_exacto_val, y_min, y_max):
    """Predice en validación, desescala y calcula el MAE contra Celsius exacto."""
    pred_esc = modelo.predecir(X_val_esc)
    pred_celsius = desescalar_salida(pred_esc, y_min, y_max)
    mae = calcular_mae(y_exacto_val, pred_celsius)
    return pred_celsius, mae


# ============================================================
# 5. PREPARACIÓN Y COMPROBACIÓN INICIAL
# ============================================================

def preparar_datos(datos=None):
    if datos is None:
        datos = cargar_datos()

    (
        X_train, X_val,
        y_exacto_train, y_ruido_train,
        y_exacto_val, y_ruido_val,
    ) = separar_datos(datos)

    # Los límites se calculan exclusivamente con entrenamiento.
    x_min, x_max = obtener_limites_entrada(X_train)
    y_min, y_max = obtener_limites_salida(y_exacto_train, y_ruido_train)

    # Escalamiento de entradas.
    X_train_esc = escalar_entrada(X_train, x_min, x_max)
    X_val_esc = escalar_entrada(X_val, x_min, x_max)

    # Escalamiento de objetivos de entrenamiento.
    y_exacto_train_esc = escalar_salida(y_exacto_train, y_min, y_max)
    y_ruido_train_esc = escalar_salida(y_ruido_train, y_min, y_max)

    # Se escalan también las referencias de validación con los mismos límites.
    y_exacto_val_esc = escalar_salida(y_exacto_val, y_min, y_max)
    y_ruido_val_esc = escalar_salida(y_ruido_val, y_min, y_max)

    return {
        "X_val": X_val,
        "X_train_esc": X_train_esc,
        "X_val_esc": X_val_esc,
        "y_exacto_train_esc": y_exacto_train_esc,
        "y_ruido_train_esc": y_ruido_train_esc,
        "y_exacto_val": y_exacto_val,
        "y_ruido_val": y_ruido_val,
        "y_exacto_val_esc": y_exacto_val_esc,
        "y_ruido_val_esc": y_ruido_val_esc,
        "limites_X": (x_min, x_max),
        "limites_y": (y_min, y_max),
    }


def graficar_temperaturas(datos, columna, titulo, archivo):

    entrenamiento = datos[
        datos["conjunto"].str.strip().str.lower() == "entrenamiento"
    ]

    validacion = datos[
        datos["conjunto"].str.strip().str.lower() == "validacion"
    ]

    plt.figure(figsize=(9, 5))

    plt.scatter(
        entrenamiento["fahrenheit"],
        entrenamiento[columna],
        label="Entrenamiento"
    )

    plt.scatter(
        validacion["fahrenheit"],
        validacion[columna],
        label="Validacion",
        marker="x"
    )

    plt.title(titulo)
    plt.xlabel("Fahrenheit (°F)")
    plt.ylabel("Celsius (°C)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(archivo, dpi=150)
    plt.show()

    plt.close()



# ============================================================
# 6. EXPERIMENTOS Y TABLA COMPARATIVA
# ============================================================

ARQUITECTURAS = [[1, 1, 1], [1, 1, 1, 1], [1, 2, 3, 1]]
SEMILLA = 42
LR = 0.5
EPOCAS = 2000


def ejecutar_experimentos(datos_preparados, RedNeuronal):
    """Entrena 3 arquitecturas con Celsius exacto y con ruido (6 modelos)."""
    y_min, y_max = datos_preparados["limites_y"]
    objetivos = [
        ("exacto", datos_preparados["y_exacto_train_esc"]),
        ("ruido", datos_preparados["y_ruido_train_esc"]),
    ]

    resultados = []
    for arq in ARQUITECTURAS:
        for tipo, y_train_esc in objetivos:
            red = RedNeuronal(arq, semilla=SEMILLA)
            historial = red.entrenar(
                datos_preparados["X_train_esc"], y_train_esc, lr=LR, epocas=EPOCAS
            )
            pred_celsius, mae = evaluar_modelo(
                red,
                datos_preparados["X_val_esc"],
                datos_preparados["y_exacto_val"],
                y_min, y_max,
            )
            resultados.append({
                "arquitectura": arq,
                "datos": tipo,
                "historial": historial,
                "pred_celsius": pred_celsius,
                "mae": mae,
            })
    return resultados


def crear_tabla(resultados):
    filas = []
    for r in resultados:
        filas.append({
            "Arquitectura": str(r["arquitectura"]),
            "Datos de entrenamiento": "Celsius exacto" if r["datos"] == "exacto" else "Celsius con ruido",
            "MAE validación (°C)": round(r["mae"], 4),
        })
    return pd.DataFrame(filas)


def tabla_a_latex(tabla, archivo):
    lineas = [
        "\\begin{tabular}{llr}",
        "\\hline",
        " & ".join(tabla.columns) + " \\\\",
        "\\hline",
    ]
    for _, fila in tabla.iterrows():
        lineas.append(" & ".join(str(v) for v in fila) + " \\\\")
    lineas += ["\\hline", "\\end{tabular}"]
    with open(archivo, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


# ============================================================
# 7. GRÁFICAS DE RESULTADOS
# ============================================================

def etiqueta_modelo(r):
    tipo = "exacto" if r["datos"] == "exacto" else "ruido"
    return f"{r['arquitectura']} {tipo}"


def graficar_perdidas(resultados, archivo="grafica_perdidas.png"):
    fig, ejes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for eje, tipo, titulo in [
        (ejes[0], "exacto", "Entrenamiento con Celsius exacto"),
        (ejes[1], "ruido", "Entrenamiento con Celsius con ruido"),
    ]:
        for r in resultados:
            if r["datos"] == tipo:
                eje.plot(r["historial"], label=str(r["arquitectura"]))
        eje.set_title(titulo)
        eje.set_xlabel("Época")
        eje.set_yscale("log")
        eje.grid(True, alpha=0.3)
        eje.legend()

    ejes[0].set_ylabel("Pérdida")
    plt.tight_layout()
    plt.savefig(archivo, dpi=150)
    plt.close()


def graficar_predicciones(resultados, datos_preparados, archivo="grafica_predicciones.png"):
    X_val = datos_preparados["X_val"].ravel()
    y_real = datos_preparados["y_exacto_val"].ravel()
    orden = np.argsort(X_val)

    fig, ejes = plt.subplots(3, 2, figsize=(11, 12), sharex=True, sharey=True)

    for eje, r in zip(ejes.ravel(), resultados):
        eje.plot(X_val[orden], y_real[orden], color="black", label="Celsius exacto")
        eje.scatter(
            X_val[orden], r["pred_celsius"].ravel()[orden],
            marker="x", label="Predicción"
        )
        eje.set_title(f"{etiqueta_modelo(r)} (MAE = {r['mae']:.3f} °C)")
        eje.grid(True, alpha=0.3)
        eje.legend()

    for eje in ejes[-1]:
        eje.set_xlabel("Fahrenheit (°F)")
    for eje in ejes[:, 0]:
        eje.set_ylabel("Celsius (°C)")

    plt.tight_layout()
    plt.savefig(archivo, dpi=150)
    plt.close()


def graficar_mae(resultados, archivo="grafica_mae.png"):
    arquitecturas = [str(a) for a in ARQUITECTURAS]
    mae_exacto = [r["mae"] for r in resultados if r["datos"] == "exacto"]
    mae_ruido = [r["mae"] for r in resultados if r["datos"] == "ruido"]

    posiciones = np.arange(len(arquitecturas))
    ancho = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(posiciones - ancho / 2, mae_exacto, ancho, label="Celsius exacto")
    plt.bar(posiciones + ancho / 2, mae_ruido, ancho, label="Celsius con ruido")
    plt.xticks(posiciones, arquitecturas)
    plt.xlabel("Arquitectura")
    plt.ylabel("MAE en validación (°C)")
    plt.title("Comparación del MAE por arquitectura")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(archivo, dpi=150)
    plt.close()


def main():
    datos = cargar_datos()
    datos_preparados = preparar_datos(datos)

    print("========== PREPARACIÓN DE DATOS ==========")
    print("Archivo CSV cargado correctamente.")
    print("Entrenamiento:", datos_preparados["X_train_esc"].shape)
    print("Validación:", datos_preparados["X_val_esc"].shape)
    print("Celsius exacto (entrenamiento):", datos_preparados["y_exacto_train_esc"].shape)
    print("Celsius con ruido (entrenamiento):", datos_preparados["y_ruido_train_esc"].shape)
    print("Límites Fahrenheit:", datos_preparados["limites_X"])
    print("Límites Celsius comunes:", datos_preparados["limites_y"])

    print("Rango X_train escalado:",
          (float(np.min(datos_preparados["X_train_esc"])),
           float(np.max(datos_preparados["X_train_esc"]))))

    print("Rango Celsius exacto escalado:",
          (float(np.min(datos_preparados["y_exacto_train_esc"])),
           float(np.max(datos_preparados["y_exacto_train_esc"]))))

    print("Rango Celsius con ruido escalado:",
          (float(np.min(datos_preparados["y_ruido_train_esc"])),
           float(np.max(datos_preparados["y_ruido_train_esc"]))))

    y_min, y_max = datos_preparados["limites_y"]
    recuperado = desescalar_salida(datos_preparados["y_exacto_val_esc"], y_min, y_max)
    print("MAE ida y vuelta del escalamiento:",
          calcular_mae(datos_preparados["y_exacto_val"], recuperado))

    print("\nPreparación terminada.")

    # GRÁFICA 1: CELSIUS EXACTO
    graficar_temperaturas(
        datos,
        "celsius_exacto",
        "Fahrenheit vs Celsius exacto",
        "grafica_celsius_exacto.png"
    )

    # GRÁFICA 2: CELSIUS CON RUIDO
    graficar_temperaturas(
        datos,
        "celsius_con_ruido",
        "Fahrenheit vs Celsius con ruido",
        "grafica_celsius_ruido.png"
    )

    print("\nGráficas generadas correctamente.")

    try:
        from red_neuronal import RedNeuronal
    except ImportError:
        print("Aún no se entrenan modelos porque falta red_neuronal.py.")
        return

    resultados = ejecutar_experimentos(datos_preparados, RedNeuronal)
    tabla = crear_tabla(resultados)
    print("\n========== RESULTADOS ==========")
    print(tabla.to_string(index=False))
    tabla.to_csv("tabla_resultados.csv", index=False)
    tabla_a_latex(tabla, "tabla_resultados.tex")
    print("\nTabla guardada en tabla_resultados.csv y tabla_resultados.tex")

    graficar_perdidas(resultados)
    graficar_predicciones(resultados, datos_preparados)
    graficar_mae(resultados)
    print("Gráficas de resultados guardadas.")


if __name__ == "__main__":
    main()
