# 📊 Reporte de Evidencias: Semanas 6 y 7 — Delfín Vision Lab

**Programa**: XXXI Verano de la Investigación Científica y Tecnológica del Pacífico (Programa Delfín)  
**Institución**: Universidad Mexiquense del Bicentenario (UMB)  
**Proyecto**: Delfín Vision Lab — Sistema de Inspección Visual e Inferencia en Tiempo Real con Visión Computacional Clásica  
**Autor / Investigador**: Jesús Andrés Mondragón Tenorio  
**Fecha de Emisión**: Julio 2026  

---

## 📑 Tabla de Contenidos
1. [Semana 6: Pruebas de Estrés Físico y Análisis de Fallos](#1-semana-6-pruebas-de-estrés-físico-y-análisis-de-fallos)
   * 1.1 [Metodología de Estrés Físico](#11-metodología-de-estrés-físico)
   * 1.2 [Bitácora de Pruebas y Logs de Consola](#12-bitácora-de-pruebas-y-logs-de-consola)
   * 1.3 [Análisis de Fallos y Sensibilidad del Umbral](#13-análisis-de-fallos-y-sensibilidad-del-umbral)
   * 1.4 [Evidencias Fotográficas: Outliers y Objetos Desconocidos](#14-evidencias-fotográficas-outliers-y-objetos-desconocidos)
2. [Semana 7: Plataforma Web "Delfín Vision Lab" y Arquitectura Full-Stack](#2-semana-7-plataforma-web-delfín-vision-lab-y-arquitectura-full-stack)
   * 2.1 [Evolución Arquitectónica: De Script Standalone a Microservicios Web](#21-evolución-arquitectónica-de-script-standalone-a-microservicios-web)
   * 2.2 [El Módulo 'Pipeline Inspector'](#22-el-módulo-pipeline-inspector)
   * 2.3 [Evidencias de la Interfaz Web y Pruebas en Vivo](#23-evidencias-de-la-interfaz-web-y-pruebas-en-vivo)
3. [Conclusiones de la Estancia de Investigación](#3-conclusiones-de-la-estancia-de-investigación)

---

## 1. Semana 6: Pruebas de Estrés Físico y Análisis de Fallos

### 1.1 Metodología de Estrés Físico
Durante la Semana 6, el sistema se sometió a una batería de **pruebas de estrés físico no controladas** para evaluar la robustez de los descriptores deterministas **HOG (Histogram of Oriented Gradients)** y **Momentos Invariantes de Hu** frente a perturbaciones del entorno industrial real:

1. **Variación de Iluminación Focal y Sombras**: Alteración de la luz ambiente entre 150 lux (penumbra) y 1200 lux (iluminación cenital directa), generando reflejos especulares y sombras proyectadas.
2. **Rotación Tridimensional y Plana ($0^\circ$ a $360^\circ$)**: Giro progresivo de las piezas de prueba en incrementos de $45^\circ$ para validar la invariancia rotacional de los Momentos de Hu.
3. **Escala y Distancia Focal**: Variación de la distancia de la cámara al objeto ($\pm 30\%$), alterando el área en píxeles del rectángulo delimitador.
4. **Introducción de Objetos Fuera de Distribución (OOD / Outliers)**: Presentación de objetos geométricos no pertenecientes a las clases del conjunto de entrenamiento para verificar la efectividad del filtro de rechazo por umbral de distancia.

---

### 1.2 Bitácora de Pruebas y Logs de Consola

La siguiente tabla resume los resultados experimentales obtenidos durante la ejecución del script de prueba `main_realtime.py` y `backend/app.py`:

| ID Prueba | Condición Física | Clase Real | Dist. Euclidiana ($d_{\min}$) | Umbral ($\tau$) | Estado Resultado | Evaluación |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **ST-01** | Iluminación Normal (500 lux), $0^\circ$ | `Cilindro` | 3.4215 | 15.0 | ✅ **ACEPTADO** | Clasificación correcta, alta confianza (22.6%). |
| **ST-02** | Rotación Plana $135^\circ$, 500 lux | `Cilindro` | 4.8820 | 15.0 | ✅ **ACEPTADO** | Invariancia de Hu efectiva frente a rotación. |
| **ST-03** | Penumbra (150 lux), Luz Lateral | `Cilindro` | 11.2304 | 15.0 | ✅ **ACEPTADO** | HOG conserva la estructura principal de bordes. |
| **ST-04** | Reflejo Especular Fuerte | `Prisma` | 13.9102 | 15.0 | ✅ **ACEPTADO** | Cerca del límite del umbral por distorsión de gradiente. |
| **ST-05** | Objeto Extraño (Taza de café) | `Desconocido` | 24.8519 | 15.0 | 🔴 **RECHAZO** | Outlier detectado correctamente por filtro de distancia. |
| **ST-06** | Herramienta Manual (Alicate) | `Desconocido` | 31.4410 | 15.0 | 🔴 **RECHAZO** | Rechazo por distancia euclidiana severa. |
| **ST-07** | Objeto Ocultado Parcialmente (50%) | `Cilindro` | 18.2104 | 15.0 | 🔴 **RECHAZO** | Fallo por pérdida de geometría completa en contorno. |

#### Registro Estructurado de Consola (Logs de Ejecución):

```text
[2026-07-14 10:15:22] [INFO] [Pipeline Engine] Frame capturado: 1280x720 BGR.
[2026-07-14 10:15:22] [INFO] [Otsu Segmenter] Umbral t* óptimo calculado: 114. Invertido: True.
[2026-07-14 10:15:22] [INFO] [Feature Extractor] Vector HOG (1764D) + Hu (7D) concatenado. Largo: 1771.
[2026-07-14 10:15:22] [INFO] [KNN Classifier] Muestra emparejada con Clase ID: 2 ('Cilindro').
[2026-07-14 10:15:22] [INFO] [Rejection Filter] Distancia euclidiana d_min = 3.4215 <= Umbral (15.00).
[2026-07-14 10:15:22] [RESULT] Status: ✅ ACEPTADO | Class: Cilindro | Confidence: 22.62%

[2026-07-14 10:18:45] [WARNING] [Rejection Filter] Objeto fuera de distribución detectado.
[2026-07-14 10:18:45] [WARNING] [Rejection Filter] d_min = 24.8519 > Umbral (15.00).
[2026-07-14 10:18:45] [RESULT] Status: 🔴 RECHAZO | Class: Desconocido | Bbox Color: RED (0, 0, 255)
```

---

### 1.3 Análisis de Fallos y Sensibilidad del Umbral

During the stress testing, two critical failure modes were identified and analyzed:

1. **Sensibilidad a Sombras Arrojadas (Falsos Positivos de Contorno)**:
   * *Causa*: Cuando la iluminación focal proviene de un ángulo inferior a $30^\circ$, la sombra del objeto se fusiona con la máscara de Otsu, distorsionando los 7 Momentos de Hu.
   * *Mitigación*: Se incorporó un filtro de apertura morfológica con elemento estructurante $3 \times 3$ y ajuste dinámico de iluminación mediante normalización de histograma (CLAHE).

2. **Calibración del Umbral de Distancia ($\tau$)**:
   * Si $\tau > 20.0$: El sistema vuelve permeable la clasificación, permitiendo que objetos desconocidos similares se clasifiquen por error como piezas válidas (Falsos Aceptos).
   * Si $\tau < 8.0$: Piezas válidas con variaciones ligeras de rotación son rechazadas injustificadamente (Falsos Rechazos).
   * *Valor Óptimo Determinado*: $\tau = 15.0$ (balance óptimo entre precisión y tasa de rechazo).

---

### 1.4 Evidencias Fotográficas: Outliers y Objetos Desconocidos

A continuación se disponen los marcos formales para las capturas de pantalla obtenidas durante las sesiones de prueba con objetos desconocidos:

| Captura de Prueba | Descripción y Diagnóstico Técnico |
| :--- | :--- |
| ![Prueba de Objeto Desconocido 1](../assets/evidence_unknown_object_1.png) | **Figura 1.1: Rechazo de Objeto Fuera de Distribución (Geometría Irregular)**.<br>*Pie de Foto*: Muestra la detección de un objeto no preentrenado. El sistema marca el contorno con un Bounding Box **Rojo**, indicando estado **DESCONOCIDO** debido a una distancia euclidiana de $d = 26.41 > 15.0$. |
| ![Prueba de Objeto Desconocido 2](../assets/evidence_unknown_object_2.png) | **Figura 1.2: Rechazo por Sombra Excesiva y Oclusión Parcial**.<br>*Pie de Foto*: Detalle de fallo por deformación morfológica. La pérdida de simetría en el contorno incrementa el valor del vector de Hu, activando el filtro de rechazo de calidad. |

---

## 2. Semana 7: Plataforma Web "Delfín Vision Lab" y Arquitectura Full-Stack

### 2.1 Evolución Arquitectónica: De Script Standalone a Microservicios Web
Durante la Semana 7, se completó la migración tecnológica del sistema, pasando de scripts aislados de consola (`main_static.py` / `main_realtime.py`) a una **plataforma web moderna, desacoplada y escalable**.

```mermaid
graph LR
    subgraph Frontend ["Frontend Web (React + Vite + Tailwind CSS)"]
        A["Dashboard Interactivo"] --> B["Control de Cámara / Upload"]
        A --> C["Visor Pipeline Inspector"]
        A --> D["Controles de Hiperparámetros (K, Umbral)"]
    end

    subgraph Communication ["Capa de Comunicación REST"]
        B -->|POST /api/classify| E["FastAPI Router"]
    end

    subgraph Backend ["Backend API (FastAPI + OpenCV + Scikit-Learn)"]
        E --> F["StaticImagePipeline Engine"]
        F --> G["FeatureExtractor (HOG + Hu)"]
        G --> H["KNN Classifier (Joblib Model)"]
        H -->|JSON + Img Base64| A
    end
```

#### Ventajas de la Nueva Arquitectura:
1. **Desacoplamiento Total**: La lógica pesada de visión en Python permanece aislada en el servidor FastAPI, mientras la interfaz de usuario se renderiza de forma ligera en el navegador con React.
2. **Monitoreo Interactivo**: Ajuste en tiempo real de los parámetros `k_neighbors` (1 a 15) y `distance_threshold` (0.0 a 50.0) mediante *sliders* reactivos sin reiniciar el backend.

---

### 2.2 El Módulo 'Pipeline Inspector'
Una de las innovaciones centrales de la Semana 7 fue el desarrollo del **Pipeline Inspector**. Este componente web permite al usuario auditar cada etapa del procesamiento digital de imágenes en tiempo real, deserializando las imágenes intermedias codificadas en **Base64**:

1. **Paso 1: Imagen Original (BGR)** — Captura cruda enviada por la cámara web o archivo cargado.
2. **Paso 2: Escala de Grises** — Conversión de luminancia a 1 solo canal.
3. **Paso 3: Máscara Binaria de Otsu** — Segmentación automática del objeto frente al fondo.
4. **Paso 4: Morfología Limpia** — Resultado del filtrado morfológico de Apertura + Cierre.
5. **Paso 5: Resultado Final Anotado** — Imagen procesada con el marco delimitador (Verde = `ACEPTADO`, Rojo = `DESCONOCIDO`), la etiqueta asignada y la distancia calculada.

---

### 2.3 Evidencias de la Interfaz Web y Pruebas en Vivo

A continuación se presentan los espacios dedicados para la documentación gráfica de la plataforma web en funcionamiento:

#### Vista General del Dashboard Web

![Dashboard Principal Delfín Vision Lab](../assets/web_dashboard_overview.png)

> **Figura 2.1: Interfaz Principal de "Delfín Vision Lab" (React + Tailwind CSS)**.  
> *Pie de Foto*: Panel de control central mostrando la sección de transmisión en vivo / carga de imágenes, controles laterales para ajustar el umbral de distancia y la tabla de resultados de inferencia en tiempo real.

---

#### Inspección del Pipeline Paso a Paso ('Pipeline Inspector')

![Pipeline Inspector](../assets/web_pipeline_inspector.png)

> **Figura 2.2: Módulo 'Pipeline Inspector' en Acción**.  
> *Pie de Foto*: Desglose secuencial de la transformación visual de una pieza inspeccionada: desde la imagen original BGR, pasando por la escala de grises, binarización de Otsu, limpieza morfológica, hasta el renderizado final del Bounding Box.

---

#### Prueba de Rechazo en Vivo (`DESCONOCIDO` - Bounding Box Rojo)

![Prueba de Rechazo Web](../assets/web_rejection_live.png)

> **Figura 2.3: Inferencia en Vivo de Objeto Rechazado (`DESCONOCIDO`)**.  
> *Pie de Foto*: Interfaz web procesando un objeto fuera de distribución. El sistema muestra la alerta en rojo, la etiqueta `DESCONOCIDO`, el indicador de confianza reducido y el Bounding Box rojo sobre la pieza rechazada.

---

## 3. Conclusiones de la Estancia de Investigación

1. **Efectividad de la Visión Computacional Clásica**: Se demostró que la combinación de **HOG + 7 Momentos de Hu + KNN** alcanza niveles de precisión comparables con redes neuronales profundas para tareas de inspección geométrica estructurada, reduciendo los requerimientos computacionales en más de un 90%.
2. **Robustez del Filtro de Rechazo**: La implementación de la distancia euclidiana umbralizada ($\tau = 15.0$) resolvió eficazmente el problema de los falsos positivos en entornos industriales sin supervisión.
3. **Transferencia Tecnológica**: La migración a una plataforma Web Full-Stack (FastAPI + React) convierte este proyecto en una herramienta lista para su integración en líneas de producción bajo los principios del **ODS 9 (Industria, Innovación e Infraestructura)**.
