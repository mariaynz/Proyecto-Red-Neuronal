import numpy as np


class RedNeuronal:
    def __init__(self, capas, semilla=42):
        """
        capas: lista de enteros, ej. [2, 2, 2] o [1, 2, 3, 1].
        semilla: entero para reproducibilidad de pesos iniciales.
        """
        if len(capas) < 2:
            raise ValueError("La arquitectura debe tener al menos capa de entrada y salida.")

        self.capas = list(capas)
        rng = np.random.default_rng(semilla)

        self.pesos = []
        self.sesgos = []

        # Inicialización aleatoria uniforme en [0.1, 1.0]
        for i in range(len(self.capas) - 1):
            W = rng.uniform(0.1, 1.0, size=(self.capas[i], self.capas[i + 1]))
            b = rng.uniform(0.1, 1.0, size=(1, self.capas[i + 1]))
            self.pesos.append(W)
            self.sesgos.append(b)

    def set_parametros(self, pesos, sesgos):
        """Permite asignar pesos y sesgos manualmente (útil para Parte 1)."""
        self.pesos = [np.array(W, dtype=float) for W in pesos]
        self.sesgos = [np.array(b, dtype=float) for b in sesgos]

    def sigmoide(self, z):
        return 1.0 / (1.0 + np.exp(-z))

    def d_sigmoide_desde_a(self, a):
        return a * (1.0 - a)

    def forward(self, X):
        """Propagación hacia adelante. Devuelve la lista de activaciones por capa."""
        X = np.atleast_2d(np.array(X, dtype=float))
        activaciones = [X]
        a = X
        for W, b in zip(self.pesos, self.sesgos):
            z = a @ W + b
            a = self.sigmoide(z)
            activaciones.append(a)
        return activaciones

    def calcular_perdida(self, y_real, y_pred):
        """Pérdida cuadrática media (con factor 1/2 para derivada limpia)."""
        return 0.5 * np.mean(np.sum((y_real - y_pred) ** 2, axis=1))

    def backpropagation(self, activaciones, y_real):
        """Calcula todos los gradientes con los parámetros actuales."""
        m = y_real.shape[0]
        grad_W = [None] * len(self.pesos)
        grad_b = [None] * len(self.sesgos)

        # Delta en la capa de salida
        a_final = activaciones[-1]
        delta = (a_final - y_real) * self.d_sigmoide_desde_a(a_final)

        # Recorrido inverso por las capas
        for i in reversed(range(len(self.pesos))):
            grad_W[i] = (activaciones[i].T @ delta) / m
            grad_b[i] = np.sum(delta, axis=0, keepdims=True) / m

            if i > 0:
                delta = (delta @ self.pesos[i].T) * self.d_sigmoide_desde_a(activaciones[i])

        return grad_W, grad_b

    def paso_entrenamiento(self, X, y, lr):
        """Ejecuta 1 iteración: forward, pérdida, gradientes y actualización simultánea."""
        X = np.atleast_2d(np.array(X, dtype=float))
        y = np.atleast_2d(np.array(y, dtype=float))

        activaciones = self.forward(X)
        perdida = self.calcular_perdida(y, activaciones[-1])
        grad_W, grad_b = self.backpropagation(activaciones, y)

        # Actualización simultánea después de calcular todos los gradientes
        for i in range(len(self.pesos)):
            self.pesos[i] -= lr * grad_W[i]
            self.sesgos[i] -= lr * grad_b[i]

        return perdida, grad_W, grad_b

    def entrenar(self, X, y, lr=0.5, epocas=1000):
        """Entrena la red durante `epocas` iteraciones y devuelve el historial de pérdida."""
        historial = []
        for _ in range(epocas):
            perdida, _, _ = self.paso_entrenamiento(X, y, lr)
            historial.append(perdida)
        return historial

    def predecir(self, X):
        """Devuelve la salida de la última capa sin modificar pesos."""
        return self.forward(X)[-1]


if __name__ == "__main__":
    # Prueba 1: Arquitectura [2, 2, 2] con 1 ejemplo (similar a Parte 1)
    red1 = RedNeuronal([2, 2, 2], semilla=42)
    X1 = np.array([[0.05, 0.10]])
    y1 = np.array([[0.01, 0.99]])
    hist1 = red1.entrenar(X1, y1, lr=0.5, epocas=1000)
    print(f"[Prueba 2-2-2] Pérdida inicial: {hist1[0]:.6f} -> Final: {hist1[-1]:.6f}")
    print(f"Predicción final: {red1.predecir(X1)}\n")

    # Prueba 2: Múltiples entradas y salidas [3, 4, 2] (simulando demo del ordinario)
    red2 = RedNeuronal([3, 4, 2], semilla=42)
    X2 = np.array([
        [0.1, 0.2, 0.3],
        [0.8, 0.1, 0.5],
        [0.4, 0.9, 0.2],
    ])
    y2 = np.array([
        [0.2, 0.8],
        [0.9, 0.1],
        [0.5, 0.5],
    ])
    hist2 = red2.entrenar(X2, y2, lr=0.5, epocas=2000)
    print(f"[Prueba 3-4-2] Pérdida inicial: {hist2[0]:.6f} -> Final: {hist2[-1]:.6f}")
    print(f"Predicciones:\n{red2.predecir(X2)}")