# 🚀 Guía de Instalación, Configuración y Solución de Problemas

Esta guía proporciona instrucciones detalladas paso a paso para desplegar el backend en **FastAPI**, el frontend en **React + Vite + Tailwind CSS**, así como la solución a errores comunes en entornos **Windows**.

---

## 📋 Requisitos Previos

Antes de iniciar la instalación, asegúrate de contar con las siguientes herramientas instaladas en tu sistema:

* **Python**: Versión `3.10.x` o `3.11.x` (64-bit).
* **Node.js**: Versión `v18.x` o superior.
* **npm**: Versión `9.x` o superior (incluido con Node.js).
* **Git**: Para el control de versiones.
* **Sistema Operativo**: Windows 10/11, Linux o macOS.

---

## ⚙️ Paso a Paso de Instalación y Despliegue

### 1. Clonar o Acceder al Repositorio
Abre tu consola de comandos o PowerShell y navega al directorio del proyecto:

```bash
cd c:/Users/Pc/Desktop/Delfin
```

---

### 2. Configurar el Entorno Virtual de Python (`venv`)

Crea y activa el entorno virtual para aislar las dependencias del proyecto:

* **En Windows (PowerShell)**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```

* **En Linux / macOS**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

---

### 3. Instalar Dependencias del Backend y Visión

Con el entorno virtual activado, actualiza `pip` e instala las dependencias declaradas:

```bash
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

*Las librerías principales instaladas son:*
* `fastapi` y `uvicorn[standard]` (Servidor web REST).
* `opencv-python` (Procesamiento digital de imágenes).
* `scikit-learn` y `scikit-image` (Extracción HOG, KNN y utilidades de ML).
* `joblib` y `numpy` (Deserialización del modelo y operaciones matriciales).

---

### 4. Entrenamiento / Verificación del Modelo KNN

Si deseas entrenar el modelo desde cero con tu propio conjunto de datos ubicado en `data/raw/` o validar el modelo existente `data/models/classifier_knn.pkl`, ejecuta:

```bash
python -m src.core.train_classifier --data-dir data/raw --resize 64
```

---

### 5. Iniciar el Servidor Backend (FastAPI)

Navega a la carpeta `backend` e inicia el servidor asíncrono con Uvicorn:

```bash
cd backend
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

* **API REST**: `http://127.0.0.1:8000`
* **Documentación Swagger / OpenAPI**: `http://127.0.0.1:8000/docs`
* **Health Check**: `http://127.0.0.1:8000/api/health`

---

### 6. Instalar e Iniciar el Frontend (React + Vite)

En una nueva ventana de terminal, navega al directorio `frontend`:

```bash
cd frontend
npm install
npm run dev
```

El servidor de desarrollo de Vite iniciará localmente:
* **Aplicación Web**: `http://localhost:5173`

---

## 🛠️ Solución de Problemas (Troubleshooting)

### 1. Bloqueo de Antivirus o PowerShell en Windows (`ExecutionPolicy`)

#### 🔴 Síntoma:
Al intentar activar el entorno virtual en PowerShell aparece el siguiente mensaje de error:
`ps1 cannot be loaded because running scripts is disabled on this system` o interrupciones silenciosas.

#### 🟢 Solución:
Habilita la ejecución de scripts en el ámbito del usuario actual ejecutando el siguiente comando en PowerShell:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Si prefieres ejecutar la sesión sin modificar la política global:

```powershell
powershell -ExecutionPolicy Bypass -File .\venv\Scripts\Activate.ps1
```

*Nota*: Si Windows Defender o tu antivirus bloquea binarios temporales de Python, agrega la carpeta del proyecto `Delfin` a la lista de exclusiones del antivirus.

---

### 2. Error de Deserialización de `FeatureExtractor` en Joblib

#### 🔴 Síntoma:
Al iniciar el servidor FastAPI o al realizar una petición a `/api/classify`, aparece un error similar a:
`AttributeError: Can't get attribute 'FeatureExtractor' on <module '__main__' ...>` o `ModuleNotFoundError: No module named 'src.core.train_classifier'`.

#### 🟢 Causa Técnica:
La librería `joblib`/`pickle` guarda la referencia del módulo original donde se definió la clase durante el entrenamiento. Cuando el modelo se entrena ejecutando `python -m src.core.train_classifier`, la referencia apuntaba a `src.core.train_classifier`. Sin embargo, al iniciar el servidor FastAPI con `uvicorn app:app`, el contexto `__main__` pertenece al ejecutable de Uvicorn.

#### 🟢 Solución Implementada en `backend/app.py`:
El servidor registra dinámicamente la clase `FeatureExtractor` en la tabla de módulos del sistema antes de cargar el archivo `.pkl`:

```python
import sys
import __main__

# Registrar FeatureExtractor en __main__ y en el namespace de entrenamiento
_main_module = sys.modules.get('__main__')
if _main_module is not None:
    setattr(_main_module, 'FeatureExtractor', FeatureExtractor)

if 'src.core.train_classifier' not in sys.modules:
    import types
    fake_module = types.ModuleType('src.core.train_classifier')
    fake_module.FeatureExtractor = FeatureExtractor
    sys.modules['src.core.train_classifier'] = fake_module
```

---

### 3. Error Proxy ECONNREFUSED en Vite (`http proxy error: ECONNREFUSED`)

#### 🔴 Síntoma:
Al subir una imagen o realizar una clasificación en la interfaz de React, la consola de Vite muestra:
`[vite] http proxy error: ECONNREFUSED 127.0.0.1:8000`.

#### 🟢 Causa:
El servidor de desarrollo de Vite está configurado para actuar como proxy enviando las peticiones con prefijo `/api` a `http://localhost:8000`, pero el backend de FastAPI no se ha iniciado o está escuchando en IPv6 (`::1`) en lugar de IPv4 (`127.0.0.1`).

#### 🟢 Solución:
1. Asegúrate de lanzar el backend **antes** de interactuar con el frontend:
   ```bash
   cd backend
   python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
   ```
2. Si persiste, verifica que la configuración en `frontend/vite.config.js` utilice la IP IPv4 explícita:
   ```javascript
   export default defineConfig({
     plugins: [react()],
     server: {
       port: 5173,
       proxy: {
         '/api': {
           target: 'http://127.0.0.1:8000',
           changeOrigin: true,
         },
       },
     },
   });
   ```
