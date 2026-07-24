# 🐬 Delfín Vision Lab

> **Sistema de Inspección Visual e Inferencia en Tiempo Real basado en Visión Computacional Clásica (HOG + Momentos de Hu + KNN) sin Deep Learning.**

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://reactjs.org/)
[![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vitejs.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

---

## 📑 Índice de Navegación Documental

Para explorar la documentación técnica completa del proyecto, consulta los siguientes módulos:

* 📐 [**Arquitectura del Sistema y Pipeline de Visión**](docs/ARCHITECTURE_AND_PIPELINE.md) — Explicación matemática de HOG, Momentos de Hu, algoritmo KNN y pipeline de procesamiento.
* 🚀 [**Guía de Instalación y Despliegue**](docs/SETUP_AND_GUIDE.md) — Manual paso a paso para entorno virtual Python, FastAPI Backend y React Frontend.
* 📊 [**Evidencias y Resultados de Semanas 6 y 7**](docs/SEMANA6_SEMANA7_EVIDENCIAS.md) — Bitácora de investigación, métricas de desempeño, matrices de confusión e inferencias en tiempo real.

---

## 🎯 Resumen Ejecutivo

**Delfín Vision Lab** es una plataforma integral de inspección visual de calidad en tiempo real orientada a la clasificación geométrica y reconocimiento de patrones en piezas industriales y objetos estructurados.

### Contexto Académico e Investigación
Este proyecto fue desarrollado en el marco del **Programa Delfín (XXXI Verano de la Investigación Científica y Tecnológica del Pacífico)** en la **Universidad Manuela Beltrán (UMB)**. Su objetivo central radica en demostrar que es posible alcanzar métricas de clasificación altamente precisas en entornos industriales restrictivos mediante el uso de **métodos deterministas y tradicionales de visión computacional**, prescindiendo completamente de arquitecturas de Deep Learning que demandan alto consumo energético e infraestructura GPU costosa.

### Impacto en el ODS 9 (Industria, Innovación e Infraestructura)
Alineado con el **Objetivo de Desarrollo Sostenible 9 (ODS 9)** de la Organización de las Naciones Unidas (ONU), el proyecto impulsa la industrialización inclusiva y sostenible mediante:
1. **Accesibilidad Tecnológica**: Inferencia ligera ejecutable en hardware embebido (Edge Computing) de bajo costo.
2. **Eficiencia Energética**: Huella de carbono mínima comparada con el entrenamiento e inferencia de redes neuronales profundas.
3. **Resiliencia e Interpretabilidad**: Descriptores matemáticos invariantes a escala, rotación y traslación con trazabilidad explicable del error.

---

## 🧩 Arquitectura del Sistema

El sistema implementa una arquitectura desacoplada cliente-servidor basada en microservicios REST, comunicando un frontend interactivo en React/Vite con un motor de inferencia en FastAPI y OpenCV.

```mermaid
graph TD
    subgraph Cliente ["💻 Cliente (Frontend React + Vite)"]
        UI["Interfaz Web (Tailwind CSS)"]
        CamStream["Captura de Video / Subida de Imagen"]
        ConfigCtrl["Control de Umbral Distancia (Threshold)"]
    end

    subgraph API ["⚡ API Server (Backend FastAPI)"]
        Endpoint["POST /api/classify"]
        HealthCheck["GET /api/health"]
        ModelLoader["AppState / Joblib Model Loader"]
    end

    subgraph CoreEngine ["🔬 Motor de Visión Computacional & ML"]
        Preproc["Segmentación BGR/HSV + Umbralización Ops"]
        CropMask["Extracción ROI & Máscara Binaria"]
        FE["FeatureExtractor (HOG + 7 Momentos de Hu Log)"]
        KNN["Clasificador KNN (k=5) + Filtro de Rechazo (Threshold)"]
    end

    CamStream -->|"HTTP Multipart / Base64"| Endpoint
    ConfigCtrl -->|"threshold_distance"| Endpoint
    Endpoint --> Preproc
    Preproc --> CropMask
    CropMask --> FE
    FE -->|"Vector Caracteristicas (1,771D)"| KNN
    ModelLoader -->|"Carga de classifier_knn.pkl"| KNN
    KNN -->|"Clasificacion: ACEPTADO / DESCONOCIDO"| Endpoint
    Endpoint -->|"JSON Response + Bounding Box Render"| UI
```

---

## ️ Stack Tecnológico

| Módulo | Tecnología | Descripción / Uso |
| :--- | :--- | :--- |
| **Backend** | `FastAPI` / `Uvicorn` | API REST asíncrona de alta velocidad para servir inferencias. |
| **Frontend** | `React` + `Vite` + `Tailwind` | SPA reactiva e interactiva con visualización de métricas en tiempo real. |
| **Visión Computacional** | `OpenCV` + `scikit-image` | Filtros espaciales, extracción de contornos, HOG y Momentos de Hu. |
| **Machine Learning** | `Scikit-Learn` | Clasificador k-Nearest Neighbors (k-NN) y escalado de descriptores. |
| **Dataset** | `COIL-100` / Datos Propios | Colección de objetos multinivel para entrenamiento y validación. |

---

## 📄 Licencia y Reconocimientos

Proyecto desarrollado bajo el marco del **Programa Delfín 2026** en la **Universidad Mexiquense del Bicentenario**. Reservados todos los derechos académicos y de investigación.
