# Proyecto: Red Neuronal desde Cero en Python

Implementación de una red neuronal totalmente conectada (*feedforward*) con activación sigmoide, pérdida cuadrática, retropropagación (*backpropagation*) y descenso de gradiente, desarrollada exclusivamente con `NumPy`, `Pandas` y `Matplotlib` (sin librerías de *deep learning* ni diferenciación automática).

## Requisitos

```bash
pip install numpy pandas matplotlib
```

## Archivos

| Archivo | Qué hace |
|---|---|
| `red_neuronal.py` | Clase `RedNeuronal(capas, semilla)`: forward, pérdida, backpropagation y descenso de gradiente |
| `parte1_verificacion.py` | Comprueba la red [2, 2, 2] contra los cálculos a mano y la entrena |
| `parte2_temperaturas.py` | Entrena los 6 modelos °F → °C (3 arquitecturas × datos exactos/con ruido) |
| `demo_ordinario.py` | Demo en vivo con otra arquitectura y otros datos |

## Cómo ejecutar

```bash
python parte1_verificacion.py      # comprobación del ejemplo de clase (gráfica en figuras/)
python parte2_temperaturas.py      # seis experimentos con el CSV (tablas y gráficas en la carpeta actual)
python demo_ordinario.py           # demo en vivo
```

## Dónde se configura la arquitectura

La arquitectura es una lista: el primer número es la entrada, el último la salida y los de en medio son las capas ocultas (por ejemplo `[1, 2, 3, 1]`).

- `parte2_temperaturas.py`: variable `ARQUITECTURAS`, junto con `SEMILLA`, `LR` y `EPOCAS`.
- `demo_ordinario.py`: variable `ARQUITECTURA` en la ZONA DE CONFIGURACIÓN.
- En cualquier otro código: `RedNeuronal([2, 2, 2], semilla=42)`.