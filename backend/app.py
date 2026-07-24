"""
Delfín Vision Lab — Backend API (FastAPI)
===========================================

Servicio REST para clasificación de objetos usando pipeline clásico
(HOG + Momentos de Hu + KNN) sin Deep Learning.

Endpoints:
    POST /api/classify  — Clasifica una imagen subida por el usuario.
    GET  /api/health    — Health check simple.
"""

from __future__ import annotations

import base64
from collections import Counter
import sys
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sklearn.base import BaseEstimator, TransformerMixin
from skimage.feature import hog

# ---------------------------------------------------------------------------
# Asegurar que la raíz del proyecto está en sys.path para importar módulos
# existentes (src/train_classifier, src/processing/static_pipeline, etc.)
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.processing.static_pipeline import StaticImagePipeline  # noqa: E402

# ---------------------------------------------------------------------------
# FeatureExtractor — Versión Sklearn-compatible para pickle
# ---------------------------------------------------------------------------
# La clase se define aquí (NO se importa de src.core.train_classifier) porque
# pickle serializa la referencia a la clase usando su módulo de origen.
# Cuando el modelo se entrenó, FeatureExtractor se guardó como
# "__main__.FeatureExtractor" o "src.core.train_classifier.FeatureExtractor".
# Al ejecutar el servidor con "uvicorn app:app", el __main__ es uvicorn,
# NO backend.app. Por eso registramos la clase explícitamente en __main__
# y sys.modules para que joblib.load() pueda encontrarla sin errores.
# ---------------------------------------------------------------------------

_DEFAULT_RESIZE: int = 64
_DEFAULT_HOG_ORIENTATIONS: int = 9
_DEFAULT_HOG_PIX_PER_CELL: int = 8
_DEFAULT_HOG_CELLS_PER_BLOCK: int = 2


class FeatureExtractor(BaseEstimator, TransformerMixin):
    """Extrae descriptores visuales HOG + Momentos de Hu.

    Compatible con Sklearn: hereda de ``BaseEstimator`` y ``TransformerMixin``
    para que pueda ser serializado/deserializado correctamente por
    ``joblib``/``pickle``.

    Attributes:
        resize_dim: Tamaño (ancho = alto) al que se redimensiona la región
            recortada del objeto antes de extraer HOG.
        hog_orientations: Número de bins de orientación para HOG.
        hog_pixels_per_cell: Tamaño de cada celda en píxeles.
        hog_cells_per_block: Celdas por bloque para normalización.
        hog_kwargs: Argumentos adicionales para ``skimage.feature.hog``.
    """

    def __init__(
        self,
        resize_dim: int = _DEFAULT_RESIZE,
        hog_orientations: int = _DEFAULT_HOG_ORIENTATIONS,
        hog_pixels_per_cell: int = _DEFAULT_HOG_PIX_PER_CELL,
        hog_cells_per_block: int = _DEFAULT_HOG_CELLS_PER_BLOCK,
        **hog_kwargs: Any,
    ) -> None:
        self.resize_dim = resize_dim
        self.hog_orientations = hog_orientations
        self.hog_pixels_per_cell = hog_pixels_per_cell
        self.hog_cells_per_block = hog_cells_per_block
        self.hog_kwargs = hog_kwargs

        # Pre-calcular longitud del vector HOG para una imagen (resize_dim²)
        n_cells = resize_dim // hog_pixels_per_cell
        n_blocks = n_cells - hog_cells_per_block + 1
        self.hog_vector_length: int = (
            n_blocks
            * n_blocks
            * hog_orientations
            * hog_cells_per_block
            * hog_cells_per_block
        )

    # ------------------------------------------------------------------
    #  Sklearn interface (Transformer)
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray | None = None, y: np.ndarray | None = None) -> FeatureExtractor:
        """No-op: el extractor no necesita entrenamiento.

        Este método existe para cumplir con la interfaz de
        ``TransformerMixin`` / ``BaseEstimator`` de Sklearn.
        """
        return self

    def transform(self, X: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """Transforma una lista de pares (crop, máscara) en vectores de características.

        Args:
            X: Lista de tuplas ``(object_crop, binary_mask_crop)`` donde cada
                elemento es una región recortada del objeto.

        Returns:
            Matriz ``(n_muestras, n_features)`` con HOG + Hu concatenados.
        """
        features_list = []
        for crop, mask in X:
            vec = self.extract_from_crop(crop, mask)
            features_list.append(vec)
        return np.array(features_list, dtype=np.float64)

    # ------------------------------------------------------------------
    #  Métodos públicos
    # ------------------------------------------------------------------

    def extract_from_crop(
        self,
        object_crop: np.ndarray,
        binary_mask_crop: np.ndarray,
    ) -> np.ndarray:
        """Extrae y concatena HOG + Hu de la región recortada.

        Args:
            object_crop: Región del objeto en BGR (ya recortada).
            binary_mask_crop: Máscara binaria de la misma región.

        Returns:
            Vector 1-D de características con ``(HOG_len + 7)`` elementos.

        Raises:
            ValueError: Si alguna de las entradas está vacía o si se
                generan valores NaN/inf en el vector resultante.
        """
        if object_crop.size == 0 or binary_mask_crop.size == 0:
            raise ValueError("La región recortada está vacía.")

        # Redimensionar a tamaño fijo para HOG
        object_resized = cv2.resize(object_crop, (self.resize_dim, self.resize_dim))
        gray_resized = cv2.cvtColor(object_resized, cv2.COLOR_BGR2GRAY)

        masc_resized = cv2.resize(
            binary_mask_crop,
            (self.resize_dim, self.resize_dim),
            interpolation=cv2.INTER_NEAREST,
        )

        # --- HOG ---
        hog_vector = self._compute_hog(gray_resized)

        # --- Momentos de Hu ---
        hu_vector = self._compute_hu_moments(masc_resized)

        # Concatenar
        features = np.concatenate([hog_vector, hu_vector])

        # Validar que no hay NaN/inf
        if not np.all(np.isfinite(features)):
            raise ValueError(
                "El vector de características contiene valores NaN o Inf."
            )

        return features

    def feature_size(self) -> int:
        """Retorna la longitud total del vector de características.

        Equivale a ``HOG_length + 7`` (Hu moments).
        """
        return self.hog_vector_length + 7

    # ------------------------------------------------------------------
    #  Métodos privados
    # ------------------------------------------------------------------

    def _compute_hog(self, gray_image: np.ndarray) -> np.ndarray:
        """Calcula el descriptor HOG sobre una imagen en grises."""
        return hog(
            gray_image,
            orientations=self.hog_orientations,
            pixels_per_cell=(self.hog_pixels_per_cell, self.hog_pixels_per_cell),
            cells_per_block=(self.hog_cells_per_block, self.hog_cells_per_block),
            **self.hog_kwargs,
        )

    @staticmethod
    def _compute_hu_moments(binary_mask: np.ndarray) -> np.ndarray:
        """Calcula los 7 Momentos de Hu invariantes con transformación log."""
        moments = cv2.moments(binary_mask)
        hu = cv2.HuMoments(moments).flatten()
        eps = 1e-10
        hu_log = -np.sign(hu) * np.log10(np.abs(hu) + eps)
        return hu_log


# ---------------------------------------------------------------------------
# Registrar FeatureExtractor en __main__ para pickle/joblib
# ---------------------------------------------------------------------------
# Cuando el servidor arranca con "uvicorn app:app", el módulo __main__ es
# el propio uvicorn, NO backend.app. joblib.load() busca la clase en el
# módulo donde fue serializada originalmente (p.ej. __main__ si se entrenó
# con "python src/core/train_classifier.py" o src.core.train_classifier si
# se entrenó con "python -m src.core.train_classifier").
#
# Para cubrir ambos casos registramos FeatureExtractor en:
#   1) sys.modules['__main__']
#   2) sys.modules['src.core.train_classifier'] (si la referencia en pickle
#      apunta ahí)
# ---------------------------------------------------------------------------

# Caso 1: Registrar en __main__
import __main__
_main_module = sys.modules.get('__main__')
if _main_module is not None:
    setattr(_main_module, 'FeatureExtractor', FeatureExtractor)

# Caso 2: Registrar en src.core.train_classifier (si no existe el módulo ya)
if 'src.core.train_classifier' not in sys.modules:
    import types
    fake_module = types.ModuleType('src.core.train_classifier')
    fake_module.FeatureExtractor = FeatureExtractor
    sys.modules['src.core.train_classifier'] = fake_module

# ---------------------------------------------------------------------------
# Configuración global
# ---------------------------------------------------------------------------
MODEL_PATH = _PROJECT_ROOT / "data" / "models" / "classifier_knn.pkl"
DEFAULT_DISTANCE_THRESHOLD: float = 15.0
DEFAULT_K_NEIGHBORS: int = 5

BGR_GREEN = (0, 200, 50)
BGR_RED = (0, 50, 200)


class AppState:
    model_payload: dict[str, Any] | None = None
    model_path: Path = MODEL_PATH

    def load_model(self) -> dict[str, Any]:
        if self.model_payload is None:
            if not self.model_path.exists():
                raise RuntimeError(
                    f"Modelo no encontrado en {self.model_path}. "
                    "Ejecuta primero: python -m src.core.train_classifier"
                )
            self.model_payload = joblib.load(self.model_path)
        return self.model_payload


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state.load_model()
        print(f"Modelo cargado desde: {state.model_path}")
    except RuntimeError as e:
        print(f"{e}")
    yield


app = FastAPI(
    title="Delfín Vision Lab API",
    version="1.0.0",
    description="API de clasificación de objetos con pipeline clásico (HOG + Hu + KNN)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================================================================
#  UTILIDADES
# ======================================================================


def _img_to_base64(img: np.ndarray, ext: str = ".png") -> str:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    success, buffer = cv2.imencode(ext, img)
    if not success:
        raise ValueError("No se pudo codificar la imagen a Base64.")
    return base64.b64encode(buffer).decode("utf-8")


def _prepare_intermediate_images(original, gray, binary, morph):
    steps = [
        ("Original", original),
        ("Escala de Grises", gray),
        ("Máscara Otsu", binary),
        ("Morfología", morph),
    ]
    return [{"label": label, "data": _img_to_base64(img)} for label, img in steps]


# ======================================================================
#  PIPELINE DE CLASIFICACIÓN
# ======================================================================


def _run_classification_pipeline(
    image_bytes: bytes,
    invert_otsu: bool = True,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    k_neighbors: int = DEFAULT_K_NEIGHBORS,
) -> dict[str, Any]:
    nparr = np.frombuffer(image_bytes, np.uint8)
    original = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError("No se pudo decodificar la imagen subida.")

    pipeline = StaticImagePipeline(invert_otsu=invert_otsu)
    gray = pipeline.to_grayscale(original)
    blurred = pipeline.apply_gaussian_blur(gray)
    binary_otsu = pipeline.apply_otsu_threshold(blurred)
    morph_cleaned = pipeline.apply_morphology(binary_otsu)
    annotated, (x, y, w, h) = pipeline.find_largest_contour(original, morph_cleaned)

    x1, y1 = max(0, x), max(0, y)
    x2 = min(original.shape[1], x + w)
    y2 = min(original.shape[0], y + h)
    object_crop = original[y1:y2, x1:x2]
    mask_crop = morph_cleaned[y1:y2, x1:x2]

    model_data = state.load_model()
    extractor: FeatureExtractor = model_data["feature_extractor"]
    features = extractor.extract_from_crop(object_crop, mask_crop)
    features_2d = features.reshape(1, -1)

    model: Any = model_data["model"]
    label_encoder: Any = model_data["label_encoder"]

    # Manual KNN voting with dynamic K - avoids mutating the singleton model
    distances, indices = model.kneighbors(features_2d, n_neighbors=k_neighbors)
    # Sklearn almacena las etiquetas de entrenamiento en _fit_y (≥1.3) o _y (<1.3)
    fit_y_attr = getattr(model, '_fit_y', getattr(model, '_y', None))
    if fit_y_attr is None:
        raise RuntimeError(
            'El modelo KNN no tiene atributo de etiquetas de entrenamiento '
            '(_fit_y ni _y). Verifica la versión de scikit-learn.'
        )
    neighbor_labels = fit_y_attr[indices[0]]
    vote_counts = Counter(neighbor_labels)
    max_count = max(vote_counts.values())
    candidates = [label for label, count in vote_counts.items() if count == max_count]
    if len(candidates) == 1:
        predicted_class_id = candidates[0]
    else:
        for i in range(k_neighbors):
            if neighbor_labels[i] in candidates:
                predicted_class_id = neighbor_labels[i]
                break

    predicted_class_name = label_encoder.inverse_transform([predicted_class_id])[0]
    min_distance = float(distances[0][0])
    confidence = round(1.0 / (1.0 + min_distance) * 100, 2)

    is_known = min_distance <= distance_threshold
    if not is_known:
        predicted_class_name = "Desconocido"
        bbox_color = BGR_RED
    else:
        bbox_color = BGR_GREEN

    cv2.rectangle(annotated, (x, y), (x + w, y + h), bbox_color, 3)

    intermediate_images = _prepare_intermediate_images(original, gray, binary_otsu, morph_cleaned)
    final_image_b64 = _img_to_base64(annotated)

    return {
        "predicted_class": predicted_class_name,
        "confidence": confidence,
        "manhattan_distance": round(min_distance, 4),
        "k_neighbors": k_neighbors,
        "distance_threshold": distance_threshold,
        "is_known": is_known,
        "bbox_color": "green" if is_known else "red",
        "bounding_box": {"x": x, "y": y, "w": w, "h": h},
        "final_image": final_image_b64,
        "pipeline_steps": intermediate_images,
    }


# ======================================================================
#  ENDPOINTS
# ======================================================================


@app.get("/api/health")
async def health():
    return {"status": "ok", "model_loaded": state.model_payload is not None}


@app.post("/api/classify")
async def classify(
    file: UploadFile = File(...),
    invert_otsu: bool = Form(True),
    k_neighbors: int = Form(DEFAULT_K_NEIGHBORS),
    distance_threshold: float = Form(DEFAULT_DISTANCE_THRESHOLD),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen.")
    if not (1 <= k_neighbors <= 15):
        raise HTTPException(status_code=422, detail="k_neighbors debe estar entre 1 y 15.")

    try:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="El archivo está vacío.")
        result = _run_classification_pipeline(
            image_bytes, invert_otsu=invert_otsu, k_neighbors=k_neighbors,
            distance_threshold=distance_threshold,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        warnings.warn(f"Error interno: {exc}")
        raise HTTPException(status_code=500, detail="Error interno del servidor.")


# ======================================================================
#  PUNTO DE ENTRADA
# ======================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
