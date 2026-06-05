import numpy as np

class RegresionLogisticaBinaria:
    """
    Algoritmo de Regresión Logística Binaria implementado en base a operaciones
    matriciales puras y optimización iterativa mediante Descenso de Gradiente.
    """
    
    def __init__(self, learning_rate=0.5, iteraciones=1000):
        """
        Constructor de la clase.
        
        Parámetros:
            learning_rate (float): Tasa de aprendizaje (alpha).
            iteraciones (int): Número máximo de iteraciones para el Descenso de Gradiente.
        """
        self.learning_rate = learning_rate
        self.iteraciones = iteraciones
        self.thetas = None  # Vector de pesos/parámetros [theta_0, theta_1, theta_2, ...]
        self.historial_costo = []
        
    def _sigmoide(self, z):
        """
        Función logística estándar para mapear valores a probabilidades en el rango (0, 1).
        
        Parámetros:
            z (numpy.ndarray): Combinación lineal (X * theta).
            
        Retorna:
            numpy.ndarray: Probabilidades resultantes del mapeo sigmoideo.
        """
        # Limitar z para evitar desbordamiento exponencial (overflow) en operaciones extremas
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))
        
    def _calcular_costo(self, h, y, m):
        """
        Calcula la función de costo de Entropía Cruzada Binaria (Binary Cross-Entropy).
        
        Parámetros:
            h (numpy.ndarray): Probabilidades predichas por el modelo (hipótesis).
            y (numpy.ndarray): Etiquetas verdaderas.
            m (int): Cantidad de muestras.
            
        Retorna:
            float: Costo calculado.
        """
        # Aplicar recorte (clipping) a h para evitar log(0) o log(1) y errores numéricos
        h_clipped = np.clip(h, 1e-15, 1.0 - 1e-15)
        
        # Fórmula matemática de entropía cruzada binaria
        costo = - (1.0 / m) * np.sum(y * np.log(h_clipped) + (1.0 - y) * np.log(1.0 - h_clipped))
        return costo
        
    def entrenar(self, X, y):
        """
        Ajusta los parámetros (thetas) del modelo utilizando el método numérico de Descenso de Gradiente.
        
        Parámetros:
            X (numpy.ndarray): Matriz de características con columna de sesgo añadida de forma (m, n).
            y (numpy.ndarray): Vector de etiquetas reales de forma (m,).
        """
        m, n = X.shape  # m: muestras, n: características (incluyendo el sesgo)
        
        # Inicializar el vector de pesos (thetas) en ceros
        self.thetas = np.zeros(n)
        self.historial_costo = []
        
        print("\n=== Iniciando Entrenamiento del Modelo ===")
        print(f"Hiperparámetros: Learning Rate = {self.learning_rate}, Iteraciones = {self.iteraciones}")
        print(f"Datos de entrada: {m} muestras con {n-1} características + término de sesgo (bias).")
        
        for i in range(1, self.iteraciones + 1):
            # 1. Combinación lineal z = X * theta
            z = np.dot(X, self.thetas)
            
            # 2. Hipótesis (predicción probabilística) h = sigmoide(z)
            h = self._sigmoide(z)
            
            # 3. Cálculo de la derivada del costo (gradiente)
            # gradiente = (1/m) * X^T * (h - y)
            gradiente = (1.0 / m) * np.dot(X.T, (h - y))
            
            # 4. Actualización de parámetros mediante el gradiente
            # theta = theta - alpha * gradiente
            self.thetas -= self.learning_rate * gradiente
            
            # 5. Cálculo y registro del costo para análisis de convergencia
            costo = self._calcular_costo(h, y, m)
            self.historial_costo.append(costo)
            
            # Mostrar progreso numérico cada 100 iteraciones
            if i % 100 == 0 or i == 1:
                print(f"Iteración {i:4d}/{self.iteraciones} - Costo: {costo:.6f}")
                
        print("=== Entrenamiento Completado ===")
        print(f"Parámetros óptimos (thetas) encontrados: {self.thetas}\n")
        
    def predecir_probabilidad(self, X_nueva):
        """
        Realiza el cálculo de probabilidad para una o más muestras dadas.
        
        Parámetros:
            X_nueva (numpy.ndarray): Características preprocesadas (con término de sesgo).
            
        Retorna:
            float o numpy.ndarray: Probabilidad calculada de fallo crítico.
        """
        if self.thetas is None:
            raise ValueError("El modelo no ha sido entrenado. Debe llamar a 'entrenar' antes de predecir.")
            
        z = np.dot(X_nueva, self.thetas)
        return self._sigmoide(z)
