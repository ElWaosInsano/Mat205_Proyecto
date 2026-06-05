import pandas as pd
import numpy as np

class DataLoader:
    """
    Clase encargada de la lectura, preprocesamiento y escalado MinMax
    de los datos de telemetría de servidores.
    """
    # Variables de clase para almacenar los parámetros de escalado (min y max)
    # permitiendo futuras consultas y escalamientos en inferencia interactiva.
    min_vals = None
    max_vals = None
    
    @staticmethod
    def cargar_datos(ruta_csv):
        """
        Lee el CSV usando pandas, separa las características de la etiqueta objetivo,
        realiza el escalado MinMax y añade el término de sesgo (bias / columna de 1s).
        
        Parámetros:
            ruta_csv (str): Ruta al archivo CSV con los datos.
            
        Retorna:
            tuple: (X_procesada, y_vector)
                - X_procesada: numpy.ndarray con los datos escalados y columna de sesgo añadida.
                - y_vector: numpy.ndarray con las etiquetas objetivo.
        """
        # Lectura del CSV usando pandas
        try:
            df = pd.read_csv(ruta_csv)
        except FileNotFoundError:
            raise FileNotFoundError(f"El archivo en la ruta '{ruta_csv}' no fue encontrado.")
        except Exception as e:
            raise Exception(f"Ocurrió un error al leer el archivo CSV: {str(e)}")
            
        # Validar columnas requeridas
        columnas_requeridas = ['uso_cpu', 'temperatura', 'estado_fallo']
        for col in columnas_requeridas:
            if col not in df.columns:
                raise ValueError(f"Falta la columna requerida '{col}' en el dataset.")
                
        # Separar características (X) y etiqueta objetivo (y)
        X = df[['uso_cpu', 'temperatura']].to_numpy()
        y = df['estado_fallo'].to_numpy()
        
        # Calcular y almacenar los parámetros de escalado (mínimos y máximos)
        DataLoader.min_vals = np.min(X, axis=0)
        DataLoader.max_vals = np.max(X, axis=0)
        
        # Evitar división por cero en características constantes (por seguridad)
        rango = DataLoader.max_vals - DataLoader.min_vals
        rango[rango == 0] = 1e-8
        
        # Escalado MinMax manual usando NumPy
        X_escalado = (X - DataLoader.min_vals) / rango
        
        # Añadir columna de unos (1s) al inicio para representar el sesgo (bias / theta_0)
        # Esto transforma X de shape (N, 2) a (N, 3)
        n_muestras = X_escalado.shape[0]
        unos = np.ones((n_muestras, 1))
        X_procesada = np.hstack((unos, X_escalado))
        
        return X_procesada, y
        
    @staticmethod
    def escalar_nueva_muestra(cpu, temp):
        """
        Aplica los parámetros de escalado MinMax almacenados en el entrenamiento
        a una muestra nueva y le añade el término de sesgo.
        
        Parámetros:
            cpu (float): Valor del uso de CPU.
            temp (float): Valor de la temperatura.
            
        Retorna:
            numpy.ndarray: Vector de características escalado con el término de sesgo listo para inferencia.
        """
        if DataLoader.min_vals is None or DataLoader.max_vals is None:
            raise ValueError(
                "Error: El DataLoader no ha calculado los parámetros de escalado. "
                "Debe cargar y preprocesar el conjunto de entrenamiento primero."
            )
            
        # Convertir a numpy array
        X_nueva = np.array([cpu, temp])
        
        # Aplicar el mismo escalamiento MinMax
        rango = DataLoader.max_vals - DataLoader.min_vals
        rango[rango == 0] = 1e-8
        X_nueva_escalada = (X_nueva - DataLoader.min_vals) / rango
        
        # Añadir término de sesgo al inicio (1s)
        # El resultado es un vector de forma [1.0, cpu_escalada, temp_escalada]
        X_con_bias = np.insert(X_nueva_escalada, 0, 1.0)
        
        return X_con_bias
