"""
Módulo de entrenamiento — Clasificador Clásico KNN (Programa Delfín)
====================================================================

Pipeline completo de Machine Learning clásico para clasificación de
objetos segmentados. Prohibido el uso de Deep Learning por restricciones
académicas.

Flujo:
    1. Escanea ``data/raw/`` buscando subcarpetas (cada una = una clase).
    2. Para cada imagen: segmenta con :class:`StaticImagePipeline`,
       extrae descriptores HOG + Momentos de Hu.
    3. Entrena un KNN con optimización de hiperparámetros vía GridSearchCV.
    4. Evalúa con matriz de confusión y reporte de clasificación.
    5. Persiste el modelo y el extractor en ``data/models/classifier_knn.pkl``.

Uso::

    python -m src.core.train_classifier
    python -m src.core.train_classifier --data-dir data/raw --resize 64
    python -m src.core.train_classifier --k-range 1,15,3 --save reports/
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from skimage.feature import hog
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Asegurar que el directorio raíz está en sys.path
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.processing.static_pipeline import StaticImagePipeline  # noqa: E402


# ======================================================================
#  CONSTANTES POR DEFECTO
# ======================================================================

_DEFAULT_RESIZE: int = 64          # Tamaño (cuadrado) al que se redimensiona
                                    # la región recortada antes de extraer HOG
_DEFAULT_HOG_ORIENTATIONS: int = 9
_DEFAULT_HOG_PIX_PER_CELL: int = 8
_DEFAULT_HOG_CELLS_PER_BLOCK: int = 2

_KNN_DEFAULT_K_RANGE: tuple[int, ...] = (1, 3, 5, 7, 9, 11, 13, 15)
_KNN_DEFAULT_METRICS: tuple[str, ...] = ("euclidean", "manhattan")

_MODEL_DIR: Path = _PROJECT_ROOT / "data" / "models"
_MODEL_FILENAME: str = "classifier_knn.pkl"
_REPORTS_DIR: Path = _PROJECT_ROOT / "data" / "processed" / "reports"


# ======================================================================
#  CLASE: FeatureExtractor
# ======================================================================

class FeatureExtractor:
    """Extrae descriptores visuales HOG + Momentos de Hu.

    Pipelines típicos concatenan ambos vectores en uno solo por imagen.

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
        """Inicializa el extractor con los parámetros de HOG.

        Args:
            resize_dim: Dimensión cuadrada (px) para redimensionar la región
                recortada antes de extraer HOG.
            hog_orientations: Número de bins del histograma de orientaciones.
            hog_pixels_per_cell: Tamaño en píxeles de cada celda.
            hog_cells_per_block: Celdas por bloque para la normalización.
            **hog_kwargs: Argumentos adicionales para ``skimage.feature.hog``
                (ej. ``block_norm=\"L2-Hys\"``).
        """
        self.resize_dim = resize_dim
        self.hog_orientations = hog_orientations
        self.hog_pixels_per_cell = hog_pixels_per_cell
        self.hog_cells_per_block = hog_cells_per_block
        self.hog_kwargs = hog_kwargs

        # Calcular y almacenar la longitud esperada del vector HOG
        # para una imagen de (resize_dim, resize_dim).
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
        """Calcula el descriptor HOG sobre una imagen en grises.

        Args:
            gray_image: Imagen en escala de grises redimensionada.

        Returns:
            Vector 1-D de HOG aplanado.
        """
        return hog(
            gray_image,
            orientations=self.hog_orientations,
            pixels_per_cell=(self.hog_pixels_per_cell, self.hog_pixels_per_cell),
            cells_per_block=(self.hog_cells_per_block, self.hog_cells_per_block),
            **self.hog_kwargs,
        )

    @staticmethod
    def _compute_hu_moments(binary_mask: np.ndarray) -> np.ndarray:
        """Calcula los 7 Momentos de Hu invariantes.

        Aplica transformación logarítmica para estabilizar los valores
        numéricos::

            hu_i = -sign(m_i) * log10(|m_i| + epsilon)

        Returns:
            Vector 1-D con 7 elementos.
        """
        moments = cv2.moments(binary_mask)
        hu = cv2.HuMoments(moments).flatten()

        # Transformación logarítmica para escalar los valores
        eps = 1e-10
        hu_log = -np.sign(hu) * np.log10(np.abs(hu) + eps)
        return hu_log


# ======================================================================
#  CLASE: DatasetLoader
# ======================================================================

class DatasetLoader:
    """Escanea el directorio de datos y carga imágenes por clase.

    Cada subcarpeta dentro de ``data/raw/`` representa una clase
    (ej. ``frutas/``, ``tazas/``). Las imágenes se segmentan con
    :class:`StaticImagePipeline` y se procesan con un
    :class:`FeatureExtractor`.
    """

    def __init__(
        self,
        data_dir: str | Path = "data/raw",
        pipeline_params: dict[str, Any] | None = None,
        feature_extractor: FeatureExtractor | None = None,
    ) -> None:
        """Inicializa el cargador de dataset.

        Args:
            data_dir: Ruta al directorio con subcarpetas de clases.
            pipeline_params: Parámetros para el constructor de
                :class:`StaticImagePipeline`. Si es ``None``, usa valores
                por defecto.
            feature_extractor: Instancia de :class:`FeatureExtractor`.
                Si es ``None``, crea una con valores por defecto.
        """
        self.data_dir = Path(data_dir)
        self.pipeline_params = pipeline_params or {}
        self.feature_extractor = feature_extractor or FeatureExtractor()

    def load(
        self,
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Carga todas las imágenes, extrae características y etiquetas.

        Returns:
            ``(X, y_encoded, class_names)`` donde:
            - ``X``: matriz de características ``(n_muestras, n_características)``
            - ``y_encoded``: etiquetas codificadas como enteros
            - ``class_names``: nombres de las clases en orden

        Raises:
            FileNotFoundError: Si ``data_dir`` no existe o no contiene
                subcarpetas.
            ValueError: Si después del procesamiento no quedan muestras
                válidas.
        """
        # 1. Descubrir clases
        class_to_images = self._scan_classes(self.data_dir)

        if not class_to_images:
            raise FileNotFoundError(
                f"No se encontraron subcarpetas dentro de {self.data_dir}.\n"
                f"Cada subcarpeta debe representar una clase "
                f"(ej. {self.data_dir / 'frutas/'}, {self.data_dir / 'tazas/'})."
            )

        class_names = sorted(class_to_images.keys())
        n_classes = len(class_names)
        print(f"📂 Clases encontradas ({n_classes}): {', '.join(class_names)}")

        for cls_name, paths in class_to_images.items():
            print(f"   • {cls_name}: {len(paths)} imágenes")

        # 2. Pipeline de segmentación (instancia reutilizable)
        pipeline = StaticImagePipeline(**self.pipeline_params)

        # 3. Procesar cada imagen y extraer características
        X_list: list[np.ndarray] = []
        y_list: list[str] = []
        skipped: int = 0

        # Calcular total de imágenes para la barra de progreso
        total_images = sum(len(v) for v in class_to_images.values())

        with tqdm(
            total=total_images,
            desc="🧠 Procesando imágenes",
            unit="img",
            ncols=80,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        ) as pbar:
            for cls_name in class_names:
                for img_path in class_to_images[cls_name]:
                    try:
                        # Segmentar
                        binary_mask, annotated, original = pipeline.run(img_path)
                        x, y, w, h = pipeline.bounding_box

                        # Recortar región del objeto (con margen de seguridad)
                        x1, y1 = max(0, x), max(0, y)
                        x2 = min(original.shape[1], x + w)
                        y2 = min(original.shape[0], y + h)

                        object_crop = original[y1:y2, x1:x2]
                        mask_crop = binary_mask[y1:y2, x1:x2]

                        # Extraer características
                        features = self.feature_extractor.extract_from_crop(
                            object_crop, mask_crop,
                        )
                        X_list.append(features)
                        y_list.append(cls_name)

                    except (ValueError, cv2.error) as exc:
                        skipped += 1
                        warnings.warn(
                            f"⏩ Imagen omitida: {img_path.name} — {exc}"
                        )
                    finally:
                        pbar.update(1)

        if skipped > 0:
            print(f"⚠️  Imágenes omitidas por errores: {skipped}")

        if len(X_list) == 0:
            raise ValueError(
                "No se pudo extraer características de ninguna imagen. "
                "Verifica que las imágenes sean válidas y contengan objetos "
                "segmentables."
            )

        if len(X_list) < 2:
            raise ValueError(
                f"Solo se obtuvo {len(X_list)} muestra(s) válida(s). "
                "Se necesitan al menos 2 para entrenar un clasificador."
            )

        # 4. Codificar etiquetas
        le = LabelEncoder()
        y_encoded = le.fit_transform(y_list)

        # Guardar el encoder como atributo para uso posterior
        self.label_encoder_ = le

        X = np.array(X_list, dtype=np.float64)
        print(f"\n✅ Dataset listo: {X.shape[0]} muestras, "
              f"{X.shape[1]} características por muestra.")

        return X, y_encoded, le.classes_.tolist()

    # ------------------------------------------------------------------
    #  Métodos privados
    # ------------------------------------------------------------------

    @staticmethod
    def _scan_classes(data_dir: Path) -> dict[str, list[Path]]:
        """Escanea subdirectorios y lista imágenes por clase.

        Args:
            data_dir: Directorio raíz con subcarpetas de clases.

        Returns:
            Diccionario ``{nombre_clase: [ruta_imagen, ...]}``.
        """
        if not data_dir.exists():
            raise FileNotFoundError(f"El directorio de datos no existe: {data_dir}")

        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif")
        class_to_images: dict[str, list[Path]] = {}

        # Ordenar para consistencia
        for subdir in sorted(data_dir.iterdir()):
            if not subdir.is_dir():
                continue

            images: list[Path] = []
            for ext in extensions:
                images.extend(sorted(subdir.glob(ext)))

            if images:
                class_to_images[subdir.name] = images

        return class_to_images


# ======================================================================
#  CLASE: ClassifierTrainer
# ======================================================================

class ClassifierTrainer:
    """Entrena, evalúa y persiste un clasificador KNN.

    Utiliza ``GridSearchCV`` para optimizar el número de vecinos ``K``
    y la métrica de distancia (Euclideana vs Manhattan).
    """

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        k_range: tuple[int, ...] = _KNN_DEFAULT_K_RANGE,
        distance_metrics: tuple[str, ...] = _KNN_DEFAULT_METRICS,
        cv_folds: int = 5,
    ) -> None:
        """Inicializa el entrenador.

        Args:
            test_size: Proporción del dataset para validación (0.2 = 20%).
            random_state: Semilla para reproducibilidad.
            k_range: Valores de ``K`` a explorar en GridSearch.
            distance_metrics: Métricas de distancia a probar.
            cv_folds: Número de folds para validación cruzada.
        """
        self.test_size = test_size
        self.random_state = random_state
        self.k_range = k_range
        self.distance_metrics = distance_metrics
        self.cv_folds = cv_folds

        # Atributos que se poblan durante el entrenamiento
        self.grid_search: GridSearchCV | None = None
        self.best_model: KNeighborsClassifier | None = None
        self.best_params_: dict[str, Any] = {}
        self.label_encoder: LabelEncoder | None = None
        self.feature_extractor: FeatureExtractor | None = None

    # ------------------------------------------------------------------
    #  Métodos públicos
    # ------------------------------------------------------------------

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_extractor: FeatureExtractor | None = None,
        label_encoder: LabelEncoder | None = None,
        cm_save_path: str | Path | None = None,
        weights: tuple[str, ...] = ("distance", "uniform"),
    ) -> tuple[KNeighborsClassifier, GridSearchCV]:
        """Entrena el clasificador KNN con búsqueda de hiperparámetros.

        Args:
            X: Matriz de características ``(n_muestras, n_características)``.
            y: Vector de etiquetas codificadas.
            feature_extractor: Extractor usado (se guarda para inferencia).
            label_encoder: Codificador de etiquetas (se guarda para
                inferencia).
            cm_save_path: Ruta para guardar la matriz de confusión.
                Si es ``None``, se guarda en ``data/processed/reports/``.
            weights: Estrategias de pesos a explorar en GridSearch.

        Returns:
            ``(best_model, grid_search)``.
        """
        self.feature_extractor = feature_extractor
        self.label_encoder = label_encoder

        # División train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        print(f"\n📊 Partición: {X_train.shape[0]} train, "
              f"{X_test.shape[0]} test")

        # Configurar GridSearchCV
        param_grid = {
            "n_neighbors": list(self.k_range),
            "metric": list(self.distance_metrics),
            "weights": list(weights),
        }

        knn_base = KNeighborsClassifier()
        self.grid_search = GridSearchCV(
            estimator=knn_base,
            param_grid=param_grid,
            cv=min(self.cv_folds, min(np.bincount(y))),
            scoring="accuracy",
            n_jobs=-1,
            verbose=0,
        )

        print("🔍 Buscando mejores hiperparámetros con GridSearchCV...")
        self.grid_search.fit(X_train, y_train)

        self.best_model = self.grid_search.best_estimator_
        self.best_params_ = self.grid_search.best_params_

        print(f"\n🏆 Mejores hiperparámetros encontrados:")
        print(f"   • K (vecinos): {self.best_params_['n_neighbors']}")
        print(f"   • Métrica distancia: {self.best_params_['metric']}")
        print(f"   • Estrategia pesos: {self.best_params_['weights']}")
        print(f"   • Accuracy (CV): {self.grid_search.best_score_:.4f}")

        # Evaluar en test (matriz de confusión se guarda una sola vez)
        self._evaluate(X_test, y_test, cm_save_path=cm_save_path)

        return self.best_model, self.grid_search

    @staticmethod
    def save_model(
        model: KNeighborsClassifier,
        label_encoder: LabelEncoder,
        feature_extractor: FeatureExtractor,
        save_path: str | Path = _MODEL_DIR / _MODEL_FILENAME,
    ) -> Path:
        """Serializa el modelo, el codificador y el extractor.

        El diccionario guardado contiene:

        .. code:: python

            {
                "model":          KNeighborsClassifier,
                "label_encoder":  LabelEncoder,
                "feature_extractor": FeatureExtractor,
                "model_params":   {...},  # hiperparámetros del modelo
                "feature_size":   int,    # longitud del vector
            }

        Args:
            model: Clasificador KNN entrenado.
            label_encoder: Codificador de etiquetas.
            feature_extractor: Extractor de características.
            save_path: Ruta donde guardar el archivo ``.pkl``.

        Returns:
            Path al archivo guardado.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model": model,
            "label_encoder": label_encoder,
            "feature_extractor": feature_extractor,
            "model_params": model.get_params(),
            "feature_size": feature_extractor.feature_size(),
        }

        joblib.dump(payload, save_path)
        return save_path

    @staticmethod
    def load_model(
        load_path: str | Path = _MODEL_DIR / _MODEL_FILENAME,
    ) -> dict[str, Any]:
        """Carga un modelo serializado desde disco.

        Args:
            load_path: Ruta al archivo ``.pkl``.

        Returns:
            Diccionario con las claves ``model``, ``label_encoder``,
            ``feature_extractor``, ``model_params``, ``feature_size``.
        """
        load_path = Path(load_path)
        if not load_path.exists():
            raise FileNotFoundError(
                f"Modelo no encontrado: {load_path}.\n"
                f"Ejecuta el entrenamiento primero."
            )
        return joblib.load(load_path)

    @staticmethod
    def plot_confusion_matrix(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: list[str],
        save_path: str | Path | None = None,
    ) -> Figure:
        """Genera y guarda la matriz de confusión con seaborn.

        Args:
            y_true: Etiquetas verdaderas.
            y_pred: Etiquetas predichas.
            class_names: Nombres de las clases.
            save_path: Ruta opcional para guardar la figura.

        Returns:
            Objeto ``Figure`` de Matplotlib.
        """
        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_xlabel("Predicción", fontsize=13)
        ax.set_ylabel("Clase Real", fontsize=13)
        ax.set_title("Matriz de Confusión — KNN Clásico", fontsize=14, fontweight="bold")

        fig.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"📈 Matriz de confusión guardada en: {save_path}")

        # Mostrar figura, tolerante a entornos headless
        try:
            plt.show()
        except Exception:
            pass  # Entorno sin display gráfico

        return fig

    # ------------------------------------------------------------------
    #  Métodos privados
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        cm_save_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Evalúa el mejor modelo en el conjunto de test.

        Args:
            X_test: Características de prueba.
            y_test: Etiquetas de prueba.
            cm_save_path: Ruta para guardar la matriz de confusión.
                Si es ``None``, se guarda en ``data/processed/reports/``.

        Returns:
            Diccionario con ``accuracy`` y ``report``.
        """
        if self.best_model is None:
            raise RuntimeError("Debes llamar a ``train()`` antes de evaluar.")

        y_pred = self.best_model.predict(X_test)
        accuracy = self.best_model.score(X_test, y_test)

        # Obtener nombres de clases
        class_names = (
            self.label_encoder.classes_.tolist()
            if self.label_encoder
            else None
        )

        print(f"\n📋 Reporte de Clasificación (Test Set):")
        print("=" * 60)
        print(
            classification_report(
                y_test,
                y_pred,
                target_names=class_names,
                digits=4,
            )
        )
        print(f"Accuracy en test: {accuracy:.4f}")

        # Guardar matriz de confusión (solo una vez)
        if cm_save_path is None:
            cm_save_path = _REPORTS_DIR / "confusion_matrix_knn.png"
        cm_save_path = Path(cm_save_path)
        cm_save_path.parent.mkdir(parents=True, exist_ok=True)

        if class_names:
            self.plot_confusion_matrix(
                y_test,
                y_pred,
                class_names,
                save_path=cm_save_path,
            )

        return {"accuracy": accuracy, "report": classification_report(y_test, y_pred, output_dict=True)}


# ======================================================================
#  CLI
# ======================================================================

def _build_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Entrenamiento de clasificador KNN clásico — Programa Delfín",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Ejemplos:\n"
            "  python -m src.core.train_classifier\n"
            "  python -m src.core.train_classifier --data-dir data/raw\n"
            "  python -m src.core.train_classifier --resize 64 --k-range 1,15,3\n"
            "  python -m src.core.train_classifier --save reports/\n"
            "  python -m src.core.train_classifier --kernel-size 7 --invert-otsu False\n"
        ),
    )

    # --- Dataset ---
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Directorio con subcarpetas de clases (defecto: data/raw).",
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=_DEFAULT_RESIZE,
        help="Tamaño (cuadrado) en píxeles para redimensionar regiones "
             f"(defecto: {_DEFAULT_RESIZE}).",
    )

    # --- Pipeline de segmentación ---
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=StaticImagePipeline.DEFAULT_KERNEL_SIZE,
        help="Tamaño del kernel Gaussiano (impar).",
    )
    parser.add_argument(
        "--open-kernel",
        type=int,
        default=StaticImagePipeline.DEFAULT_OPEN_KERNEL,
        help="Tamaño del kernel de apertura morfológica (impar).",
    )
    parser.add_argument(
        "--close-kernel",
        type=int,
        default=StaticImagePipeline.DEFAULT_CLOSE_KERNEL,
        help="Tamaño del kernel de cierre morfológico (impar).",
    )
    parser.add_argument(
        "--invert-otsu",
        type=lambda v: v.lower() in ("true", "1", "yes"),
        default=StaticImagePipeline.DEFAULT_INVERT_OTSU,
        help="THRESH_BINARY_INV (True) o THRESH_BINARY (False).",
    )

    # --- KNN ---
    parser.add_argument(
        "--k-range",
        type=str,
        default="1,3,5,7,9,11,13,15",
        help="Rango de valores K separados por coma (defecto: 1,3,5,7,9,11,13,15).",
    )
    parser.add_argument(
        "--distance-metrics",
        type=str,
        default="euclidean,manhattan",
        help="Métricas de distancia separadas por coma.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporción para validation split (defecto: 0.2).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Número de folds para validación cruzada (defecto: 5).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Semilla para reproducibilidad (defecto: 42).",
    )

    # --- Output ---
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Directorio donde guardar reportes y figuras "
             "(defecto: data/processed/reports/).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(_MODEL_DIR / _MODEL_FILENAME),
        help=f"Ruta del modelo serializado (defecto: {_MODEL_DIR / _MODEL_FILENAME}).",
    )

    return parser


def main() -> None:
    """Punto de entrada principal del entrenamiento."""
    parser = _build_parser()
    args = parser.parse_args()

    print("=" * 60)
    print("   🧪 Entrenamiento: Clasificador Clásico KNN")
    print("   📦 Programa Delfín — Visión por Computadora")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Configurar extractor de características
    # ------------------------------------------------------------------
    k_range = tuple(int(k.strip()) for k in args.k_range.split(","))
    distance_metrics = tuple(m.strip() for m in args.distance_metrics.split(","))

    feature_extractor = FeatureExtractor(
        resize_dim=args.resize,
    )
    print(f"\n🔧 Extractor de características:")
    print(f"   • HOG: orientations=9, cells={args.resize}//8, blocks=(2,2)")
    print(f"   • Hu: 7 momentos invariantes (transformación log)")
    print(f"   • Vector final: {feature_extractor.feature_size()} dimensiones")

    # ------------------------------------------------------------------
    # 2. Cargar dataset
    # ------------------------------------------------------------------
    pipeline_params = {
        "kernel_size": args.kernel_size,
        "open_kernel": args.open_kernel,
        "close_kernel": args.close_kernel,
        "invert_otsu": args.invert_otsu,
    }

    loader = DatasetLoader(
        data_dir=args.data_dir,
        pipeline_params=pipeline_params,
        feature_extractor=feature_extractor,
    )

    try:
        X, y, class_names = loader.load()
    except (FileNotFoundError, ValueError) as e:
        print(f"\n❌ Error al cargar dataset: {e}", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # 3. Entrenar clasificador
    # ------------------------------------------------------------------
    trainer = ClassifierTrainer(
        test_size=args.test_size,
        random_state=args.random_state,
        k_range=k_range,
        distance_metrics=distance_metrics,
        cv_folds=args.cv_folds,
    )

    # Determinar ruta de la matriz de confusión (evita duplicados)
    if args.save:
        cm_save_path = Path(args.save)
        if cm_save_path.suffix:
            cm_save_path = cm_save_path.parent / "confusion_matrix_knn.png"
        else:
            cm_save_path = cm_save_path / "confusion_matrix_knn.png"
    else:
        cm_save_path = None  # Usa default en _evaluate()

    best_model, grid_search = trainer.train(
        X,
        y,
        feature_extractor=feature_extractor,
        label_encoder=loader.label_encoder_,
        cm_save_path=cm_save_path,
    )

    # ------------------------------------------------------------------
    # 4. Persistir modelo
    # ------------------------------------------------------------------
    model_path = Path(args.model_path)
    saved_path = ClassifierTrainer.save_model(
        best_model,
        trainer.label_encoder,
        feature_extractor,
        save_path=model_path,
    )
    print(f"\n💾 Modelo guardado en: {saved_path.resolve()}")

    print("\n🎉 Entrenamiento completado exitosamente.")


if __name__ == "__main__":
    main()
