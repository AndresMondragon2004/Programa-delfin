# 📐 Arquitectura del Sistema y Pipeline de Visión Computacional

Este documento ofrece una explicación técnica, matemática y algorítmica detallada del motor de visión computacional y clasificación en **Delfín Vision Lab**.

---

## 🔬 Pipeline de Procesamiento Digital de Imágenes

El pipeline de visión está diseñado en **Python** utilizando la librería **OpenCV** (`opencv-python`). Su propósito es transformar imágenes crudas BGR en una Región de Interés (ROI) binaria limpia y apta para la extracción de descriptores deterministas.

```mermaid
flowchart LR
    A["🖼️ Imagen BGR"] --> B["🔲 Escala de Grises"]
    B --> C["🌫️ Filtro Gaussiano"]
    C --> D["📊 Binarización de Otsu"]
    D --> E["🧹 Morfología Mat."]
    E --> F["📦 Detección Contorno & ROI"]
    F --> G["📊 Vector de Caracterizaciones (1,771D)"]
```

### 1. Conversión a Escala de Grises (Luminancia)
Para reducir la dimensionalidad de 3 canales de color (BGR) a 1 solo canal de intensidad de luz $Y$, se aplica la combinación lineal ponderada estándar ITU-R BT.601:

$$Y(x, y) = 0.299 \cdot R(x, y) + 0.587 \cdot G(x, y) + 0.114 \cdot B(x, y)$$

* **Implementación en OpenCV**: `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`
* **Propósito**: Eliminar variaciones de cromaticidad no relevantes y concentrar el análisis en la textura y bordes.

---

### 2. Suavizado y Filtrado Gaussiano
Para atenuar el ruido de alta frecuencia (ruido espacial gaussiano o térmico del sensor) previo a la binarización, se convoluciona la imagen con un núcleo Gaussiano bidimensional $G(x, y)$:

$$G(x, y) = \frac{1}{2\pi\sigma^2} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$$

* **Parámetros por defecto**: Kernels de tamaño $5 \times 5$ (impar) con desviación estándar calculada automáticamente por OpenCV según el tamaño.
* **Implementación**: `cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)`

---

### 3. Segmentación mediante Binarización de Otsu
El algoritmo de Otsu es un método no paramétrico e invariante que calcula automáticamente el umbral óptimo $t^*$ maximizando la varianza entre clases ($\sigma_B^2$) de los píxeles del fondo ($C_0$) y del objeto ($C_1$):

$$\sigma_B^2(t) = w_0(t) \cdot w_1(t) \cdot \left[\mu_0(t) - \mu_1(t)\right]^2$$

Donde:
* $w_0(t), w_1(t)$ son las probabilidades acumuladas de las clases $C_0$ y $C_1$.
* $\mu_0(t), \mu_1(t)$ son las medias de intensidad para cada clase bajo el umbral $t$.

* **Manejo de Inversión (`THRESH_BINARY_INV`)**:
  Para garantizar que la región del objeto siempre resulte en píxeles **blancos** (valor 255) sobre fondo **negro** (valor 0), se aplica la bandera invertida:
  
  $$\text{Dst}(x, y) = \begin{cases} 0 & \text{si } I(x, y) > t^* \\ 255 & \text{en otro caso} \end{cases}$$

* **Implementación**: `cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)`

---

### 4. Limpieza Morfología Matemática
Las operaciones morfológicas permiten corregir imperfecciones estructurales en la máscara binaria resultante:

1. **Apertura Morfológica ($\circ$)**: Se define como una erosión ($\ominus$) seguida de una dilatación ($\oplus$) con un elemento estructurante $B_{3 \times 3}$:

   $$A \circ B = (A \ominus B) \oplus B$$

   * *Efecto*: Elimina pequeñas partículas aisladas y ruido tipo sal y pimienta en el fondo.

2. **Cierre Morfológico ($\bullet$)**: Se define como una dilatación ($\oplus$) seguida de una erosión ($\ominus$) con un elemento estructurante $B_{5 \times 5}$:

   $$A \bullet B = (A \oplus B) \ominus B$$

   * *Efecto*: Rellena huecos internos dentro del objeto y conecta componentes desarticuladas en sus bordes.

* **Implementación**:
  ```python
  kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
  kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
  opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)
  cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)
  ```

---

### 5. Detección de Contorno y Extracción de ROI
1. Se extraen las curvas continuas utilizando el algoritmo de Suzuki (`cv2.RETR_EXTERNAL`, `cv2.CHAIN_APPROX_SIMPLE`).
2. Se selecciona el contorno de área máxima $C_{\max} = \arg\max_{c} \text{Area}(c)$.
3. Se calcula el rectángulo delimitador (*Bounding Box*) alineado con los ejes: $(x, y, w, h) = \text{cv2.boundingRect}(C_{\max})$.
4. Se recortan las regiones del objeto tanto en la imagen a color como en la máscara binaria (`object_crop`, `mask_crop`).

---

## 📐 Vector de Características (1,771 Dimensiones)

Cada objeto segmentado se convierte en un vector denso de punto flotante de **1,771 dimensiones**, compuesto por la concatenación de dos descriptores fundamentales.

$$\mathbf{v}_{\text{total}} = \big[ \mathbf{v}_{\text{HOG}} \; (1,764\text{D}) \;\;\parallel\;\; \mathbf{v}_{\text{Hu}} \; (7\text{D}) \big] \in \mathbb{R}^{1771}$$

```
+-------------------------------------------------------------+-----------------------+
|                 Histogram of Oriented Gradients             |   Momentos de Hu      |
|                        (1,764 Bins)                         |     (7 Valores)       |
+-------------------------------------------------------------+-----------------------+
| 49 bloques x 4 celdas/bloque x 9 bins de orientación = 1764  | h1, h2, h3, ..., h7   |
+-------------------------------------------------------------+-----------------------+
```

### A. Histogram of Oriented Gradients (HOG) — 1,764 Bins
HOG captura la estructura de la forma y los bordes locales mediante la distribución de las orientaciones del gradiente:

1. **Redimensionamiento Fijo**: La región recortada se ajusta a un tamaño estandarizado de $64 \times 64$ píxeles.
2. **Cálculo de Gradientes**:
   $$G_x = I(x+1, y) - I(x-1, y), \quad G_y = I(x, y+1) - I(x, y-1)$$
   $$\text{Magnitud } M(x,y) = \sqrt{G_x^2 + G_y^2}, \quad \text{Ángulo } \theta(x,y) = \arctan\left(\frac{G_y}{G_x}\right)$$

3. **Configuración de Bloques y Celdas**:
   * **Orientaciones**: 9 bins en el rango $[0^\circ, 180^\circ]$.
   * **Píxeles por celda**: $8 \times 8$ px $\implies \lfloor 64 / 8 \rfloor = 8$ celdas por eje.
   * **Celdas por bloque**: $2 \times 2$ celdas $\implies$ Desplazamiento de bloque con paso de 1 celda.
   * **Número de bloques por eje**: $8 - 2 + 1 = 7$ bloques.
   * **Bloques totales**: $7 \times 7 = 49$ bloques.

4. **Dimensión del Vector HOG**:
   $$\text{Dim}_{\text{HOG}} = (\text{Bloques Horizontal}) \times (\text{Bloques Vertical}) \times (\text{Celdas por Bloque}) \times (\text{Bins}) = 7 \times 7 \times (2 \times 2) \times 9 = 1,764 \text{ bins}$$

---

### B. Momentos Invariantes de Hu — 7 Valores
Los momentos de Hu se derivan de los momentos centrales normalizados de la máscara binaria $\eta_{pq}$ para otorgar **invariancia matemática estricta a traslación, escala y rotación**:

$$\mu_{pq} = \sum_{x} \sum_{y} (x - \bar{x})^p (y - \bar{y})^q f(x, y), \quad \eta_{pq} = \frac{\mu_{pq}}{\mu_{00}^\gamma}, \quad \gamma = \frac{p+q}{2} + 1$$

A partir de $\eta_{pq}$, se formulan las 7 combinaciones de Hu ($h_1$ a $h_7$). Para estabilizar el rango dinámico y evitar problemas de escala en el clasificador, se aplica una **transformación logarítmica signada**:

$$h_i^{\text{log}} = -\text{sign}(h_i) \cdot \log_{10}\left(|h_i| + \epsilon\right), \quad \epsilon = 10^{-10}$$

* **Dimensión**: $7$ valores continuos.

---

## 🤖 Clasificador KNN y Mecanismo de Rechazo de Outliers

### 1. Algoritmo k-Nearest Neighbors (KNN)
El clasificador de $k$-vecinos más cercanos asigna una etiqueta basándose en la votación mayoritaria de las $k$ muestras de entrenamiento más próximas en el espacio de características 1,771-dimensional ($k=5$ o $k=3$ configurable).

### 2. Distancia Euclidiana y Manhattan
Para evaluar la proximidad entre un vector de consulta $\mathbf{x}$ y una muestra almacenada $\mathbf{y}_i$:

$$\text{Distancia Manhattan } (L_1): d_{L1}(\mathbf{x}, \mathbf{y}_i) = \sum_{j=1}^{1771} |x_j - y_{i, j}|$$

$$\text{Distancia Euclidiana } (L_2): d_{L2}(\mathbf{x}, \mathbf{y}_i) = \sqrt{\sum_{j=1}^{1771} (x_j - y_{i, j})^2}$$

### 3. Mecanismo de Rechazo por Umbral (`--dist-threshold`)
Para evitar **falsos positivos** cuando se presenta una pieza defectuosa, no vista o fuera del conjunto de entrenamiento (*outlier* / *out-of-distribution*), el sistema evalúa la distancia mínima hacia la clase ganadora $d_{\min}$:

$$\text{Decisión}(d_{\min}, \tau) = \begin{cases} 
\text{ClasePredicha (ACEPTADO)} & \text{si } d_{\min} \le \tau \\ 
\text{"Desconocido" (DESCONOCIDO)} & \text{si } d_{\min} > \tau 
\end{cases}$$

Donde $\tau$ representa la constante `distance_threshold` (por defecto $15.0$).

### 4. Fórmula de Confianza Derivada
La confianza relativa $C$ reportada en la API y el frontend se expresa inversamente proporcional a la distancia del vecino más cercano:

$$\text{Confianza (\%)} = \left( \frac{1}{1 + d_{\min}} \right) \times 100\%$$
