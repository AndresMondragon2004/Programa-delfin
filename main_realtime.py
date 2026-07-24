"""
Script de Ejecución en Tiempo Real — Clasificador KNN (Programa Delfín)
======================================================================

Captura video en vivo desde la cámara web, segmenta objetos usando el
pipeline clásico (Grises → Gaussiano → Otsu → Morfología → Contornos),
extrae un vector HOG + Hu Moments (1771 dimensiones) y predice la clase
con el clasificador KNN entrenado.

Clases soportadas:
    limones, tomates, fresas, taza

Uso:
    python main_realtime.py                              # Cámara por defecto
    python main_realtime.py --camera 1                   # Cámara secundaria
    python main_realtime.py --area 3000                  # Umbral de área mínimo
    python main_realtime.py --invert                     # Objeto oscuro/fondo claro
    python main_realtime.py --no-debug                   # Oculta ventana de debug
    python main_realtime.py --k-neighbors 7              # Suavizar con K=7
    python main_realtime.py --model data/models/classifier_knn.pkl

Controles:
    q  →  Salir de la aplicación
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Asegurar que el directorio raíz está en sys.path
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.core.train_classifier import ClassifierTrainer, FeatureExtractor  # noqa: E402
from src.processing.static_pipeline import StaticImagePipeline  # noqa: E402


# ======================================================================
#  CONSTANTES
# ======================================================================

_MODEL_PATH: Path = _PROJECT_ROOT / "data" / "models" / "classifier_knn.pkl"

# Parámetros del pipeline de segmentación (sincronizados con StaticImagePipeline)
# Si modificas estos valores, ajusta también StaticImagePipeline.DEFAULT_*
_GAUSSIAN_KERNEL: int = StaticImagePipeline.DEFAULT_KERNEL_SIZE
_OPEN_KERNEL: int = StaticImagePipeline.DEFAULT_OPEN_KERNEL
_CLOSE_KERNEL: int = StaticImagePipeline.DEFAULT_CLOSE_KERNEL

# Área mínima (px²) para considerar un contorno como objeto válido
_DEFAULT_MIN_AREA: int = 2000

# Colores BGR
_GREEN: tuple[int, int, int] = (0, 255, 0)
_RED: tuple[int, int, int] = (0, 0, 255)
_WHITE: tuple[int, int, int] = (255, 255, 255)

# ---------------------------------------------------------------------------
#  RECURSOS COMPARTIDOS (kernel morfológico)
# ---------------------------------------------------------------------------
_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_OPEN_KERNEL, _OPEN_KERNEL))
_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_CLOSE_KERNEL, _CLOSE_KERNEL))


# ======================================================================
#  PROCESAMIENTO DE FRAME
# ======================================================================

def segment_frame(frame: np.ndarray, invert: bool = False) -> np.ndarray:
    """Aplica el pipeline de segmentación clásica sobre un frame BGR.

    Pipeline:
        1. Escala de grises
        2. Filtro Gaussiano (kernel 5×5)
        3. Umbral de Otsu
        4. Apertura morfológica (kernel 3) + Cierre (kernel 5)

    Args:
        frame: Imagen BGR de entrada.
        invert: Si es ``True`` usa ``THRESH_BINARY_INV`` (objeto oscuro sobre
            fondo claro). Si es ``False`` usa ``THRESH_BINARY`` (objeto claro
            sobre fondo oscuro). Por defecto ``False``.

    Returns:
        Máscara binaria limpia (255 = objeto, 0 = fondo).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (_GAUSSIAN_KERNEL, _GAUSSIAN_KERNEL), 0)

    threshold_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(blurred, 0, 255, threshold_type + cv2.THRESH_OTSU)

    # Apertura → elimina ruido blanco aislado
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _KERNEL_OPEN)
    # Cierre → rellena huecos negros dentro del objeto
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _KERNEL_CLOSE)

    return closed


def find_largest_contour_info(
    binary: np.ndarray,
    min_area: int,
) -> tuple[int, int, int, int] | None:
    """Encuentra el bounding box del contorno más grande que supere el umbral.

    Args:
        binary: Máscara binaria.
        min_area: Área mínima en píxeles cuadrados.

    Returns:
        ``(x, y, w, h)`` o ``None`` si no hay contorno válido.
    """
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    if area < min_area:
        return None

    return cv2.boundingRect(largest)


# ======================================================================
#  INTERFAZ VISUAL
# ======================================================================

def draw_prediction(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
    confidence: float,
    inference_ms: float,
    box_color: tuple[int, int, int] = _GREEN,
) -> None:
    """Dibuja el rectángulo y la etiqueta de predicción (in-place).

    Args:
        frame: Frame BGR original (se modifica in-place).
        bbox: ``(x, y, w, h)`` del objeto detectado.
        label: Nombre de la clase predicha.
        confidence: Confianza de la predicción (probabilidad).
        inference_ms: Tiempo de inferencia en milisegundos.
        box_color: Color BGR del rectángulo (defecto: verde).
    """
    x, y, w, h = bbox

    # --- Rectángulo alrededor del objeto ---
    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

    # --- Etiqueta de clase ---
    label_text = f"{label} ({confidence:.1%})"
    infer_text = f"{inference_ms:.1f} ms"

    # Calculamos tamaño del texto para el fondo
    (lw, lh), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    (iw, ih), _ = cv2.getTextSize(infer_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

    # Fondo semitransparente para el texto de clase (parte superior)
    label_y = max(y - 10, 25)
    cv2.rectangle(
        frame,
        (x, label_y - lh - 6),
        (x + lw + 8, label_y + 4),
        (0, 0, 0,),
        -1,  # Relleno
    )
    cv2.putText(
        frame, label_text,
        (x + 4, label_y - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2, cv2.LINE_AA,
    )

    # --- Tiempo de inferencia (parte inferior de la caja) ---
    infer_y = y + h + 24
    cv2.rectangle(
        frame,
        (x, infer_y - ih - 4),
        (x + iw + 8, infer_y + 4),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        frame, infer_text,
        (x + 4, infer_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1, cv2.LINE_AA,
    )


def draw_info_panel(
    frame: np.ndarray,
    fps: float,
    model_name: str,
) -> None:
    """Dibuja un panel de información en la esquina superior izquierda (in-place).

    Args:
        frame: Frame BGR (se modifica in-place).
        fps: Fotogramas por segundo actuales.
        model_name: Nombre del modelo cargado.
    """
    # Fondo semitransparente en la esquina superior izquierda
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (260, 78), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(
        frame, f"FPS: {fps:.1f}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, _GREEN, 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"Modelo: {model_name}",
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, _WHITE, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame, "[q] Salir",
        (16, 74),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA,
    )


# ======================================================================
#  PREDICCIÓN
# ======================================================================

def predict_from_crop(
    frame: np.ndarray,
    binary_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    extractor: FeatureExtractor,
    model: object,
    label_encoder: object,
) -> tuple[str, float, float, np.ndarray]:
    """Recorta, extrae características, predice y obtiene distancia al vecino más cercano.

    Args:
        frame: Frame BGR completo.
        binary_mask: Máscara binaria completa.
        bbox: ``(x, y, w, h)`` del bounding box.
        extractor: Extractor de características.
        model: Clasificador KNN entrenado.
        label_encoder: Codificador de etiquetas.

    Returns:
        ``(class_name, confidence, min_distance, features)`` donde
        ``min_distance`` es la distancia al vecino más cercano
        según la métrica del KNN (Manhattan, Euclideana, etc.).
    """
    x, y, w, h = bbox

    # Recortar con bounds seguros
    x1, y1 = max(0, x), max(0, y)
    x2 = min(frame.shape[1], x + w)
    y2 = min(frame.shape[0], y + h)

    object_crop = frame[y1:y2, x1:x2]
    mask_crop = binary_mask[y1:y2, x1:x2]

    # Extraer características
    features = extractor.extract_from_crop(object_crop, mask_crop)
    features_2d = features.reshape(1, -1)

    # Distancia al vecino más cercano vía kneighbors()
    distances, _ = model.kneighbors(features_2d)
    min_distance = float(distances[0][0])

    # Predecir
    class_id = model.predict(features_2d)[0]
    class_name = label_encoder.inverse_transform([class_id])[0]

    # Obtener probabilidades (KNeighborsClassifier siempre tiene predict_proba)
    probas = model.predict_proba(features_2d)[0]
    confidence = float(probas[class_id])

    return class_name, confidence, min_distance, features


# ======================================================================
#  ARGUMENTOS DE LÍNEA DE COMANDOS
# ======================================================================

def _build_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos."""
    parser = argparse.ArgumentParser(
        description="Clasificador KNN en tiempo real — Programa Delfín",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Controles durante la ejecución:\n"
            "  q  →  Salir\n"
            "\nEjemplos:\n"
            "  python main_realtime.py\n"
            "  python main_realtime.py --camera 1\n"
            "  python main_realtime.py --area 3000\n"
            "  python main_realtime.py --invert\n"
            "  python main_realtime.py --no-debug\n"
            "  python main_realtime.py --k-neighbors 7\n"
            "  python main_realtime.py --model data/models/classifier_knn.pkl --camera 0\n"
        ),
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Índice de la cámara web (defecto: 0).",
    )
    parser.add_argument(
        "--area",
        type=int,
        default=_DEFAULT_MIN_AREA,
        help=f"Área mínima en píxeles para detectar un objeto (defecto: {_DEFAULT_MIN_AREA}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(_MODEL_PATH),
        help=f"Ruta al modelo .pkl (defecto: {_MODEL_PATH}).",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=640,
        help="Ancho de redimensión del frame para acelerar procesamiento (defecto: 640).",
    )
    parser.add_argument(
        "--resize-height",
        type=int,
        default=480,
        help="Alto de redimensión del frame (defecto: 480).",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        default=False,
        help="Invierte el umbral Otsu: usa THRESH_BINARY_INV (objeto oscuro / "
             "fondo claro). Por defecto usa THRESH_BINARY (objeto claro / "
             "fondo oscuro).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=True,
        help="Muestra una ventana auxiliar con la máscara binaria de Otsu "
             "en tiempo real para monitorear la silueta (defecto: activado). "
             "Desactivar con --no-debug.",
    )
    parser.add_argument(
        "--no-debug",
        action="store_false",
        dest="debug",
        help="Desactiva la ventana de depuración de la máscara binaria.",
    )
    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=None,
        metavar="K",
        help="Número de vecinos (K) para el clasificador KNN. Sobrescribe el "
             "valor entrenado. Útil para suavizar la clasificación con valores "
             "más altos (ej. 7, 9, 11). Por defecto usa el K óptimo del modelo.",
    )
    parser.add_argument(
        "--dist-threshold",
        type=float,
        default=500.0,
        metavar="FLOAT",
        help="Umbral de distancia máxima para rechazo de clasificación. Si la "
             "distancia al vecino más cercano supera este valor, la predicción "
             "se rechaza y se asigna la etiqueta 'Desconocido' (bounding box "
             "rojo). Útil para filtrar objetos no vistos durante el "
             "entrenamiento o ruido en la escena. "
             "(defecto: 500.0, calibrar observando la distancia impresa "
             "en consola).",
    )
    return parser


# ======================================================================
#  CICLO PRINCIPAL
# ======================================================================

def main() -> None:
    """Punto de entrada — bucle principal de captura y clasificación."""
    parser = _build_parser()
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # 1. Cargar el modelo entrenado
    # ------------------------------------------------------------------
    model_path = Path(args.model)
    print("=" * 60)
    print("   🤖 Clasificador KNN — Tiempo Real")
    print("   📦 Programa Delfín — Visión por Computadora")
    print("=" * 60)

    print(f"\n📂 Cargando modelo desde: {model_path.resolve()}")
    if not model_path.exists():
        print(f"❌ Error: No se encontró el modelo en {model_path}", file=sys.stderr)
        print("   Ejecuta primero: python -m src.core.train_classifier", file=sys.stderr)
        sys.exit(1)

    model_data = ClassifierTrainer.load_model(model_path)
    model = model_data["model"]
    label_encoder = model_data["label_encoder"]
    feature_extractor = model_data["feature_extractor"]
    feature_size = model_data.get("feature_size", 1771)

    if label_encoder is None:
        print("❌ Error: El modelo cargado no contiene un codificador de etiquetas (label_encoder).", file=sys.stderr)
        print("   El archivo .pkl fue generado por una versión anterior con un error.", file=sys.stderr)
        print("   Ejecuta el entrenamiento nuevamente para generar un modelo válido:", file=sys.stderr)
        print("     python -m src.core.train_classifier", file=sys.stderr)
        sys.exit(1)

    print(f"   • Vector de características: {feature_size} dimensiones")
    classes = label_encoder.classes_.tolist()
    print(f"   • Clases: {', '.join(classes)}")
    print(f"   • Hiperparámetros: {model_data['model_params']}")

    # Sobrescribir K si el usuario lo especifica
    if args.k_neighbors is not None:
        if args.k_neighbors < 1:
            print("❌ Error: --k-neighbors debe ser >= 1.", file=sys.stderr)
            sys.exit(1)
        k_original = model.get_params().get("n_neighbors", "?")
        model.set_params(n_neighbors=args.k_neighbors)
        print(f"   • K-vecinos sobrescrito: {k_original} → {args.k_neighbors}")

    # ------------------------------------------------------------------
    # 2. Inicializar captura de video
    # ------------------------------------------------------------------
    print(f"\n📷 Inicializando cámara (índice {args.camera})...")
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("   ⚠️  No se pudo conectar con CAP_DSHOW, intentando backend predeterminado...")
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"❌ Error: No se pudo abrir la cámara con índice {args.camera}.", file=sys.stderr)
        sys.exit(1)

    # Configurar resolución de captura
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.resize_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.resize_height)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"   • Resolución: {actual_w}×{actual_h}")
    print(f"\n▶️  Ejecutando... Presiona 'q' en la ventana para salir.\n")

    # ------------------------------------------------------------------
    # 3. Bucle principal
    # ------------------------------------------------------------------
    window_name = "Delfín — Clasificador KNN en Tiempo Real"
    debug_window = "Mascara Binaria (Otsu)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Variables para FPS
    fps_start = time.perf_counter()
    frame_count = 0
    fps_display = 0.0
    debug_window_closed: bool = False

    min_area = args.area
    use_invert = args.invert
    show_debug = args.debug

    while True:
        # --- Capturar frame ---
        ret, frame = cap.read()
        if not ret:
            print("⚠️  No se pudo recibir el frame. Saliendo...")
            break

        # Redimensionar si la resolución difiere de la capturada
        if frame.shape[1] != actual_w or frame.shape[0] != actual_h:
            frame = cv2.resize(frame, (actual_w, actual_h))

        # --- Segmentación ---
        thresh = segment_frame(frame, use_invert)

        # --- Buscar contorno válido ---
        bbox = find_largest_contour_info(thresh, min_area)

        # --- Predicción (si hay objeto) ---
        prediction_text = "Sin objeto"
        confidence_val = 0.0
        inference_time = 0.0

        if bbox is not None:
            t0 = time.perf_counter()
            try:
                class_name, conf, min_dist, _ = predict_from_crop(
                    frame, thresh, bbox,
                    feature_extractor, model, label_encoder,
                )
                inference_time = (time.perf_counter() - t0) * 1000  # ms

                # --- Lógica de rechazo basada en distancia ---
                if min_dist > args.dist_threshold:
                    prediction_text = "Desconocido"
                    confidence_val = 0.0
                    box_color = _RED
                    print(f"🔴 RECHAZO | Distancia: {min_dist:.4f} | "
                          f"Umbral: {args.dist_threshold} | "
                          f"Vecino más cercano era: {class_name}")
                else:
                    prediction_text = class_name
                    confidence_val = conf
                    box_color = _GREEN
                    print(f"✅ ACEPTADO | Distancia: {min_dist:.4f} | "
                          f"Clase: {class_name} | Confianza: {conf:.1%}")

            except (ValueError, cv2.error) as exc:
                prediction_text = f"Error: {exc}"
                confidence_val = 0.0
                inference_time = 0.0
                box_color = _RED

            # --- Dibujar rectángulo y etiqueta ---
            draw_prediction(
                frame, bbox,
                prediction_text, confidence_val, inference_time,
                box_color=box_color,
            )
        # No se imprime nada cuando no hay objeto para no saturar la consola.
        # El usuario puede calibrar el umbral observando las distancias impresas
        # cuando SÍ hay detección.

        # --- Panel de información ---
        draw_info_panel(frame, fps_display, "KNN Clásico")

        # --- Mostrar frame ---
        cv2.imshow(window_name, frame)

        # --- Ventana de debug (máscara binaria) ---
        if show_debug:
            cv2.imshow(debug_window, thresh)
            debug_window_closed = False
        elif not debug_window_closed:
            # Cerrar la ventana una sola vez al desactivar
            try:
                cv2.destroyWindow(debug_window)
            except cv2.error:
                pass
            finally:
                debug_window_closed = True

        # --- Calcular FPS (actualizar cada 15 frames) ---
        frame_count += 1
        if frame_count >= 15:
            elapsed = time.perf_counter() - fps_start
            fps_display = frame_count / elapsed
            frame_count = 0
            fps_start = time.perf_counter()

        # --- Control de salida ---
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("👋 Tecla 'q' presionada. Cerrando aplicación...")
            break

    # ------------------------------------------------------------------
    # 4. Limpieza
    # ------------------------------------------------------------------
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Aplicación cerrada correctamente.")


if __name__ == "__main__":
    main()
