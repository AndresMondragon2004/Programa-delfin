"""Pipeline interactivo de procesamiento de imagenes con OpenCV.

Este modulo expone la clase :class:`VisionPipeline`, pensada para ajustar
parametros basicos de vision por computadora en tiempo real mediante
trackbars de OpenCV.
"""

from __future__ import annotations

import cv2
import numpy as np

# Re-export del pipeline para imágenes estáticas
from .static_pipeline import StaticImagePipeline  # noqa: F401


class VisionPipeline:
    """Procesa frames BGR con suavizado Gaussiano, conversion HSV y Canny.

    La clase crea una ventana de controles con trackbars para ajustar los
    umbrales de Canny y el tamano del kernel Gaussiano mientras el programa
    esta en ejecucion.
    """

    CONTROL_WINDOW = "VisionPipeline Controls"
    CANNY_MIN_TRACKBAR = "Canny Min"
    CANNY_MAX_TRACKBAR = "Canny Max"
    GAUSSIAN_KERNEL_TRACKBAR = "Gaussian Kernel"
    MIN_AREA_TRACKBAR = "Min Area"
    MIN_CONTOUR_AREA = 1000

    def __init__(
        self,
        default_canny_min: int = 50,
        default_canny_max: int = 150,
        default_kernel_size: int = 5,
        default_min_area: int = 500,
    ) -> None:
        """Inicializa la ventana de controles y sus trackbars.

        Args:
            default_canny_min: Umbral inferior inicial para Canny, entre 0 y 255.
            default_canny_max: Umbral superior inicial para Canny, entre 0 y 255.
            default_kernel_size: Tamano inicial del kernel Gaussiano. Se ajusta
                al valor impar valido mas cercano dentro del rango [1, 15].
            default_min_area: Area minima en pixeles para considerar contornos.
        """
        self.default_canny_min = int(np.clip(default_canny_min, 0, 255))
        self.default_canny_max = int(np.clip(default_canny_max, 0, 255))
        self.default_kernel_size = self._normalize_kernel_size(default_kernel_size)
        self.default_min_area = int(np.clip(default_min_area, 0, 10000))
        self.gui_enabled = False

        self._create_controls()

    def process_frame(
        self,
        frame: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
        """Procesa un frame BGR y retorna detecciones por contorno.

        El flujo aplicado es:
        1. Validar que el frame exista y tenga contenido.
        2. Aplicar filtro Gaussiano con el kernel configurado por trackbar.
        3. Convertir el frame suavizado de BGR a HSV.
        4. Aplicar Canny sobre una version en escala de grises del frame
           suavizado, usando los umbrales configurados por trackbar.
        5. Extraer contornos externos, filtrar ruido por area y dibujar cajas
           delimitadoras sobre una copia del frame original.

        Args:
            frame: Imagen de entrada en formato BGR, como arreglo NumPy.

        Returns:
            Una tupla con:
            ``annotated_frame``: frame original con rectangulos verdes dibujados.
            ``edges``: mascara de bordes generada por Canny.
            ``bounding_boxes``: lista de cajas ``(x, y, w, h)`` detectadas.

        Raises:
            ValueError: Si el frame es ``None``, no es un arreglo NumPy, esta
                vacio o no tiene tres canales BGR.
        """
        self._validate_frame(frame)

        canny_min, canny_max, kernel_size, _ = self._read_parameters()
        blurred = cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)
        _hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, canny_min, canny_max)

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        annotated_frame = frame.copy()
        bounding_boxes: list[tuple[int, int, int, int]] = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.MIN_CONTOUR_AREA:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            bounding_boxes.append((x, y, w, h))
            cv2.rectangle(
                annotated_frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2,
            )

        return annotated_frame, edges, bounding_boxes

    def close(self) -> None:
        """Cierra la ventana de controles si fue creada correctamente."""
        if self.gui_enabled:
            cv2.destroyWindow(self.CONTROL_WINDOW)
            self.gui_enabled = False

    def _create_controls(self) -> None:
        """Crea la ventana y trackbars de OpenCV.

        En entornos sin soporte grafico, OpenCV puede lanzar ``cv2.error``.
        En ese caso el pipeline conserva valores por defecto y sigue siendo
        usable para procesamiento por lotes o pruebas automatizadas.
        """
        try:
            cv2.namedWindow(self.CONTROL_WINDOW, cv2.WINDOW_NORMAL)
            cv2.createTrackbar(
                self.CANNY_MIN_TRACKBAR,
                self.CONTROL_WINDOW,
                self.default_canny_min,
                255,
                self._noop,
            )
            cv2.createTrackbar(
                self.CANNY_MAX_TRACKBAR,
                self.CONTROL_WINDOW,
                self.default_canny_max,
                255,
                self._noop,
            )
            cv2.createTrackbar(
                self.GAUSSIAN_KERNEL_TRACKBAR,
                self.CONTROL_WINDOW,
                self.default_kernel_size,
                15,
                self._noop,
            )
            cv2.createTrackbar(
                self.MIN_AREA_TRACKBAR,
                self.CONTROL_WINDOW,
                self.default_min_area,
                10000,
                self._noop,
            )
            self.gui_enabled = True
        except cv2.error:
            self.gui_enabled = False

    def _read_parameters(self) -> tuple[int, int, int, int]:
        """Lee y normaliza los parametros actuales de los trackbars."""
        if self.gui_enabled:
            canny_min = cv2.getTrackbarPos(
                self.CANNY_MIN_TRACKBAR,
                self.CONTROL_WINDOW,
            )
            canny_max = cv2.getTrackbarPos(
                self.CANNY_MAX_TRACKBAR,
                self.CONTROL_WINDOW,
            )
            kernel_size = cv2.getTrackbarPos(
                self.GAUSSIAN_KERNEL_TRACKBAR,
                self.CONTROL_WINDOW,
            )
            min_area = cv2.getTrackbarPos(
                self.MIN_AREA_TRACKBAR,
                self.CONTROL_WINDOW,
            )
        else:
            canny_min = self.default_canny_min
            canny_max = self.default_canny_max
            kernel_size = self.default_kernel_size
            min_area = self.default_min_area

        canny_min = int(np.clip(canny_min, 0, 255))
        canny_max = int(np.clip(canny_max, 0, 255))
        if canny_min > canny_max:
            canny_min, canny_max = canny_max, canny_min

        kernel_size = self._normalize_kernel_size(kernel_size)
        min_area = int(np.clip(min_area, 0, 10000))

        if self.gui_enabled:
            cv2.setTrackbarPos(
                self.GAUSSIAN_KERNEL_TRACKBAR,
                self.CONTROL_WINDOW,
                kernel_size,
            )

        return canny_min, canny_max, kernel_size, min_area

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        """Valida que el frame tenga estructura BGR utilizable."""
        if frame is None:
            raise ValueError("El frame recibido es None.")
        if not isinstance(frame, np.ndarray):
            raise ValueError("El frame debe ser un arreglo NumPy.")
        if frame.size == 0:
            raise ValueError("El frame recibido esta vacio.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("El frame debe tener tres canales en formato BGR.")

    @staticmethod
    def _normalize_kernel_size(value: int) -> int:
        """Convierte un valor cualquiera en un kernel impar entre 1 y 15."""
        kernel_size = int(np.clip(value, 1, 15))
        if kernel_size % 2 == 0:
            kernel_size += 1
        return min(kernel_size, 15)

    @staticmethod
    def _noop(_: int) -> None:
        """Callback requerido por OpenCV para trackbars."""
        return None
