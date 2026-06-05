import os
import sys
import numpy as np

# Asegurar que el directorio raiz del proyecto este en el path de busqueda
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import DataLoader
from src.model import RegresionLogisticaBinaria

def safe_print(text, end='\n'):
    """
    Imprime texto en la consola de manera segura, evitando excepciones 
    de codificacion (UnicodeEncodeError) en consolas de Windows heredadas.
    """
    encoding = sys.stdout.encoding or 'utf-8'
    try:
        sys.stdout.write(text + end)
        sys.stdout.flush()
    except UnicodeEncodeError:
        try:
            safe_text = text.encode(encoding, errors='replace').decode(encoding)
            sys.stdout.write(safe_text + end)
            sys.stdout.flush()
        except Exception:
            # Fallback definitivo en caso de cualquier otro problema de I/O
            print(text.encode('ascii', errors='ignore').decode('ascii'))

def limpiar_pantalla():
    """Limpia la consola segun el sistema operativo."""
    os.system('cls' if os.name == 'nt' else 'clear')

def asegurar_dataset():
    """Verifica si el dataset existe y lo genera si es necesario."""
    ruta_csv = os.path.join('data', 'dataset.csv')
    if not os.path.exists(ruta_csv):
        safe_print("[AVISO] No se encontro 'data/dataset.csv'. Generando dataset de simulación...")
        try:
            from data.generate_data import generar_dataset
            generar_dataset()
        except ImportError:
            safe_print("[ERROR] No se pudo cargar el modulo de generacion de datos 'data/generate_data.py'.")
            safe_print("Por favor, ejecute primero: python data/generate_data.py")
            sys.exit(1)
        except Exception as e:
            safe_print(f"[ERROR] Error al generar el dataset: {e}")
            sys.exit(1)

def mostrar_cabecera():
    safe_print("==================================================================")
    safe_print("    UNIVERSIDAD - MAT205 METODOS NUMERICOS (FASE 2)               ")
    safe_print("    Regresion Logistica Binaria - Optimizacion por Descenso de Gradiente")
    safe_print("    Caso de Uso: Prediccion de Fallo Critico en Servidores        ")
    safe_print("==================================================================")

def ejecutar_consola_interactiva(modelo):
    """Bucle interactivo para ingresar valores de CPU y temperatura e inferir."""
    safe_print("\n" + "=" * 50)
    safe_print("            MODULO DE INFERENCIA EN VIVO")
    safe_print("=" * 50)
    safe_print("Ingrese los datos de telemetria del servidor para estimar la")
    safe_print("probabilidad de fallo en tiempo real. Escriba 'salir' para finalizar.")
    safe_print("-" * 50)
    
    while True:
        try:
            # Entrada de CPU
            entrada_cpu = input("\nIngrese Uso de CPU (0.0 a 100.0) %: ").strip().lower()
            if entrada_cpu == 'salir':
                safe_print("\n[INFO] Finalizando la sesion de inferencia interactiva. ¡Hasta pronto!")
                break
                
            # Entrada de Temperatura
            entrada_temp = input("Ingrese Temperatura (40.0 a 95.0) C: ").strip().lower()
            if entrada_temp == 'salir':
                safe_print("\n[INFO] Finalizando la sesion de inferencia interactiva. ¡Hasta pronto!")
                break
            
            # Conversion y validaciones
            try:
                cpu = float(entrada_cpu)
                temp = float(entrada_temp)
            except ValueError:
                safe_print("[ERROR] Entrada invalida. Por favor, introduzca valores numericos validos.")
                continue
                
            if not (0.0 <= cpu <= 100.0):
                safe_print("[ADVERTENCIA] El uso de CPU ingresado esta fuera del rango normal (0 a 100).")
                safe_print("Se procedera con el calculo, pero tenga en cuenta que el modelo se entreno con telemetria controlada.")
                
            if not (40.0 <= temp <= 95.0):
                safe_print("[ADVERTENCIA] La temperatura ingresada esta fuera del rango normal (40 a 95).")
                safe_print("Se procedera con el calculo, pero tenga en cuenta que el modelo se entreno con telemetria controlada.")
            
            # 1. Escalar la muestra usando los parametros ajustados (MinMax)
            # 2. Agregar el bias
            muestra_escalada = DataLoader.escalar_nueva_muestra(cpu, temp)
            
            # 3. Realizar prediccion probabilistica
            probabilidad = modelo.predecir_probabilidad(muestra_escalada)
            
            # 4. Clasificacion segun umbral de decision (0.5) y diagnostico textual
            limite_umbral = 0.5
            if probabilidad >= limite_umbral:
                diagnostico = "ALERTA CRITICA: Peligro de Fallo del Servidor muy Probable."
                icono = "[!] "
                color_alerta = "\033[91m"  # Rojo en terminales compatibles
            else:
                diagnostico = "ESTADO ESTABLE: Funcionamiento del Servidor Normal."
                icono = "[OK] "
                color_alerta = "\033[92m"  # Verde en terminales compatibles
                
            reset_color = "\033[0m"
            
            # Mostrar resultados
            safe_print("\n---------------- Resultados del Diagnostico ----------------")
            safe_print(f" CPU Simulada:       {cpu:.2f} %")
            safe_print(f" Temp Simulada:      {temp:.2f} C")
            safe_print(f" Probabilidad exacta: {probabilidad * 100:.4f} %")
            
            # Mostrar diagnostico de forma segura
            mensaje = f"{icono}{diagnostico}"
            safe_print(f" Diagnostico:        {color_alerta}{mensaje}{reset_color}")
            safe_print("------------------------------------------------------------")
            
        except Exception as e:
            safe_print(f"[ERROR INESPERADO] {str(e)}")

def main():
    limpiar_pantalla()
    mostrar_cabecera()
    
    # Asegurar que existan datos
    asegurar_dataset()
    
    # Cargar y preprocesar
    ruta_csv = os.path.join('data', 'dataset.csv')
    safe_print(f"\n[INFO] Cargando y preprocesando datos de '{ruta_csv}'...")
    try:
        X, y = DataLoader.cargar_datos(ruta_csv)
        safe_print("[INFO] Datos cargados exitosamente.")
    except Exception as e:
        safe_print(f"[ERROR] Error al cargar los datos: {e}")
        sys.exit(1)
        
    # Inicializar el modelo con hiperparametros estables
    # learning_rate = 0.5, iteraciones = 1000
    modelo = RegresionLogisticaBinaria(learning_rate=0.5, iteraciones=1000)
    
    # Entrenar el modelo
    modelo.entrenar(X, y)
    
    # Desplegar la seccion interactiva en consola
    ejecutar_consola_interactiva(modelo)

if __name__ == '__main__':
    main()
