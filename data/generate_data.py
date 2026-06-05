import os
import numpy as np
import pandas as pd

def generar_dataset(semilla=42):
    """
    Genera un conjunto de datos simulados para telemetría de servidores.
    
    Parámetros:
        semilla (int): Semilla para asegurar la reproducibilidad.
    """
    np.random.seed(semilla)
    n_muestras = 500
    
    # Simular características continuas
    # uso_cpu: de 0.0 a 100.0 (distribución uniforme con ligeras variaciones)
    uso_cpu = np.random.uniform(0.0, 100.0, n_muestras)
    
    # temperatura: de 40.0 a 95.0. 
    # Generalmente a mayor uso de CPU, mayor temperatura del hardware.
    # Modelamos una relación lineal base para temperatura + fluctuación térmica aleatoria.
    temp_base = 40.0 + 0.4 * uso_cpu
    temp_ruido = np.random.normal(0.0, 5.0, n_muestras)
    temperatura = np.clip(temp_base + temp_ruido, 40.0, 95.0)
    
    # Relación lógica matemática para el estado de fallo
    # Combinación lineal de uso_cpu y temperatura que influye en la probabilidad de fallo
    # Término de sesgo negativo (indica que el fallo es raro en condiciones de reposo)
    beta_0 = -12.5
    beta_cpu = 0.08
    beta_temp = 0.12
    
    # Agregar factor de ruido aleatorio a la combinación lineal para simular variabilidad real
    ruido_sistema = np.random.normal(0.0, 1.0, n_muestras)
    z = beta_0 + beta_cpu * uso_cpu + beta_temp * temperatura + ruido_sistema
    
    # Mapear a probabilidad usando la función logística (sigmoide)
    probabilidad = 1.0 / (1.0 + np.exp(-z))
    
    # Muestreo Bernoulli para decidir el estado final de fallo (0: normal, 1: fallo)
    estado_fallo = (np.random.rand(n_muestras) < probabilidad).astype(int)
    
    # Crear DataFrame
    df = pd.DataFrame({
        'uso_cpu': np.round(uso_cpu, 2),
        'temperatura': np.round(temperatura, 2),
        'estado_fallo': estado_fallo
    })
    
    # Crear carpeta data si no existe
    os.makedirs('data', exist_ok=True)
    
    # Guardar en CSV
    ruta_salida = os.path.join('data', 'dataset.csv')
    df.to_csv(ruta_salida, index=False)
    print(f"[INFO] Dataset generado con éxito en '{ruta_salida}'.")
    print(f"       - Total registros: {n_muestras}")
    print(f"       - Casos normales (0): {np.sum(estado_fallo == 0)}")
    print(f"       - Casos con fallo (1): {np.sum(estado_fallo == 1)}")

if __name__ == '__main__':
    generar_dataset()
