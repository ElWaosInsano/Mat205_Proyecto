# Sistema Predictivo de Fallos en Servidores - Regresión Logística Binaria (MAT205)

Este proyecto corresponde al desarrollo práctico de la **Fase 2** para la asignatura **MAT205 (Métodos Numéricos)**. Consiste en la implementación nativa y de raíz del modelo matemático de **Regresión Logística Binaria** con optimización mediante **Descenso de Gradiente**, sin depender de librerías de aprendizaje automático de alto nivel (como Scikit-Learn). 

---

## 1. Descripción Técnica

El sistema tiene como propósito resolver un problema clásico de clasificación dentro del ámbito de la Ingeniería de Sistemas: **predecir la ocurrencia de un fallo crítico en un servidor de producción** basándose en métricas de telemetría continua de hardware.

### Variables del Modelo
* **Variables Continuas Explicativas (Entrada):**
  * $x_1$: **Uso de CPU** (Escala continua de $0.0\%$ a $100.0\%$).
  * $x_2$: **Temperatura del Procesador** (Escala continua de $40.0^\circ\text{C}$ a $95.0^\circ\text{C}$).
* **Variable Discreta Categórica (Salida):**
  * $y$: **Estado de Fallo** ($0$: Normal, $1$: Fallo Crítico).

### Fundamentos Matemáticos y Numéricos

1. **Escalamiento de Características (Feature Scaling):**
   Para optimizar la convergencia del Descenso de Gradiente y evitar oscilaciones e inestabilidades numéricas debido a las diferencias de magnitud de las variables, se aplica un escalado manual **MinMax** sobre el vector de características original:
   $$x' = \frac{x - x_{\text{min}}}{x_{\text{max}} - x_{\text{min}}}$$

2. **Término de Sesgo (Bias):**
   Se añade un término constante $1.0$ a la matriz de características para representar el sesgo ($\theta_0$), transformando la entrada de dos características a un vector de tres dimensiones: $X = [1, x'_1, x'_2]$.

3. **Función de Activación (Sigmoide):**
   La probabilidad estimada de fallo crítico se calcula a partir de la combinación lineal de los parámetros óptimos $\theta$ y la entrada $X$, mapeada a través de la función logística estándar:
   $$h_\theta(X) = \sigma(\theta^T X) = \frac{1}{1 + e^{-\theta^T X}}$$

4. **Función de Costo (Entropía Cruzada Binaria):**
   La minimización se realiza sobre la función de costo de entropía cruzada, la cual evalúa el error promedio del modelo:
   $$J(\theta) = -\frac{1}{m} \sum_{i=1}^m \left[ y^{(i)} \log(h_\theta(X^{(i)})) + (1 - y^{(i)}) \log(1 - h_\theta(X^{(i)})) \right]$$
   *(Se incluye una tolerancia o "clipping" numérico en $[10^{-15}, 1 - 10^{-15}]$ sobre $h_\theta(X)$ para evitar indeterminaciones de $\log(0)$).*

5. **Optimización por Descenso de Gradiente:**
   Los parámetros vectoriales $\theta$ se actualizan de forma iterativa y síncrona en la dirección opuesta al gradiente de la función de costo:
   $$\theta := \theta - \alpha \frac{1}{m} X^T (h_\theta(X) - y)$$
   Donde $\alpha$ representa la tasa de aprendizaje (*learning rate*).

---

## 2. Arquitectura del Repositorio

La estructura de directorios del proyecto se organiza de forma modular bajo el siguiente esquema:

```text
MAT205_Proyecto/
│
├── data/
│   └── generate_data.py     # Script matemático para generar el dataset simulado
│
├── src/
│   ├── __init__.py          # Declaración de src como paquete de Python
│   ├── data_loader.py       # Módulo encargado de la lectura, escalado MinMax y bias
│   ├── model.py             # Implementación pura del algoritmo de clasificación y gradiente
│   └── main.py              # Componente orquestador del entrenamiento y consola interactiva
│
└── requirements.txt         # Especificación de dependencias del proyecto (pandas, numpy)
```

### Detalle de Módulos

* **`data/generate_data.py`**: Simula el comportamiento del sistema generando 500 registros con una relación lógica entre el incremento de CPU/Temperatura y la probabilidad de fallo, añadiendo ruido normal aleatorio para aproximarlo a un entorno real. Escribe los resultados en `data/dataset.csv`.
* **`src/data_loader.py`**: Carga el archivo CSV en memoria, separa las variables e implementa el escalado MinMax. Almacena internamente las cotas máximas y mínimas calculadas en el entrenamiento para utilizarlas en caliente sobre nuevas entradas.
* **`src/model.py`**: Define la clase `RegresionLogisticaBinaria`. Realiza la multiplicación de matrices pura para computar la sigmoide, el costo de entropía cruzada y la actualización de los coeficientes de pesos $\theta$.
* **`src/main.py`**: Limpia la terminal, orquesta la carga y el entrenamiento del modelo (hiperparámetros por defecto: $\alpha=0.5$, iteraciones=1000) y despliega una terminal interactiva segura en consola para realizar pruebas unitarias en caliente.

---

## 3. Guía de Despliegue y Ejecución

Sigue estos pasos en la consola para clonar, configurar e iniciar el software en tu máquina local:

### Paso 1: Instalación de Dependencias
Asegúrate de contar con Python instalado en su versión 3.8 o superior. Instala las librerías matemáticas requeridas ejecutando:
```bash
pip install -r requirements.txt
```

### Paso 2: Generación del Dataset de Simulación
Antes de entrenar el modelo, debes generar el archivo de telemetría de entrenamiento ejecutando el script correspondiente:
```bash
python data/generate_data.py
```
*(Esto creará la carpeta `data/` y el archivo `dataset.csv` con 500 muestras simuladas de telemetría).*

### Paso 3: Ejecución del Orquestador y Consola Interactiva
Inicia el proceso de optimización numérica y levanta la interfaz interactiva con el comando:
```bash
python src/main.py
```

Durante la ejecución, el script:
1. Entrenará el clasificador mostrando la disminución del valor de costo cada 100 iteraciones.
2. Presentará los coeficientes $\theta$ óptimos convergidos.
3. Te solicitará de forma iterativa ingresar valores de telemetría reales (CPU y Temperatura) para emitir diagnósticos preventivos al instante. Escribe `salir` para terminar el programa de consola.
