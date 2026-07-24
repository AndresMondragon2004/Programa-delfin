"""
Pipeline clásico de procesamiento de imágenes — Programa Delfín.

Este módulo implementa un pipeline completo de visión por computadora
**sin Deep Learning**, utilizando exclusivamente técnicas clásicas de
OpenCV:

    1. Preprocesamiento  (escala de grises + filtro Gaussiano)
    2. Segmentación      (umbralización de Otsu)
    3. Morfología        (apertura + cierre para limpiar la máscara)
    4. Contornos         (contorno más grande + rectángulo delimitador)
    5. Visualización     (Matplotlib: Original → Máscara → Anotada)

Typical usage::

    from src.processing.static_pipeline import StaticImagePipeline

    pipeline = StaticImagePipeline()
    pipeline.run("data/raw/mi_imagen.jpg")
    pipeline.show_results()
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


class StaticImagePipeline:
    """Pipeline completo de visión clásica sobre una imagen estática.

    El flujo está dividido en métodos públicos individuales para facilitar
    la experimentación y la depuración independiente de cada etapa.

    Attributes:
        image_path: Ruta de la imagen cargada.
        original: Imagen BGR original (sin modificar).
        gray: Versión en escala de grises.
        blurred: Versión suavizada con filtro Gaussiano.
        binary_mask: Máscara binaria limpia tras Otsu + morfología.
        annotated: Imagen original con el rectángulo verde dibujado.
        bounding_box: Tupla ``(x, y, w, h)`` del objeto más grande.
    """

    # ------------------------------------------------------------------
    # Configuración por defecto (puede sobrescribirse vía constructor)
    # --------------------------------------------------------    ----------
    DEFAULT_KERNEL_SIZE: int = 5          # Kernel Gaussiano (impar)
    DEFAULT_OPEN_KERNEL: int = 3          # Kernel de apertura (impar)
    DEFAULT_CLOSE_KERNEL: int = 5         # Kernel de cierre (impar)
    RECT_COLOR: tuple[int, int, int] = (0, 255, 0)   # Verde BGR
    RECT_THICKNESS: int = 2
    DEFAULT_INVERT_OTSU: bool = True      # THRESH_BINARY_INV (True) o THRESH_BINARY (False)

    def __init__(
        self,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        open_kernel: int = DEFAULT_OPEN_KERNEL,
        close_kernel: int = DEFAULT_CLOSE_KERNEL,
        invert_otsu: bool = DEFAULT_INVERT_OTSU,
    ) -> None:
        """Inicializa el pipeline con los tamaños de kernel deseados.

        Args:
            kernel_size: Tamaño del kernel del filtro Gaussiano (impar).
            open_kernel: Tamaño del kernel para apertura morfológica (impar).
            close_kernel: Tamaño del kernel para cierre morfológico (impar).
            invert_otsu: Si ``True`` (default), usa ``THRESH_BINARY_INV`` para
                que el objeto segmentado aparezca **blanco** sobre fondo negro.
                Si ``False``, usa ``THRESH_BINARY`` (objeto oscuro sobre fondo
                claro). Ajusta según la imagen de entrada.

        Raises:
            ValueError: Si algún kernel no es impar positivo.
        """
        self.kernel_size = self._validate_kernel(kernel_size, "kernel_size")
        self.open_kernel = self._validate_kernel(open_kernel, "open_kernel")
        self.close_kernel = self._validate_kernel(close_kernel, "close_kernel")
        self.invert_otsu = invert_otsu

        # Atributos que se poblan al ejecutar el pipeline
        self.image_path: str | Path = ""
        self.original: np.ndarray = np.array([])
        self.gray: np.ndarray = np.array([])
        self.blurred: np.ndarray = np.array([])
        self.binary_mask: np.ndarray = np.array([])
        self.annotated: np.ndarray = np.array([])
        self.bounding_box: tuple[int, int, int, int] = (0, 0, 0, 0)

    # ==================================================================
    #     MÉTODOS PÚBLICOS — Pipeline completo
    # ==================================================================

    def run(
        self,
        image_path: str | Path,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ejecuta el pipeline completo sobre la imagen indicada.

        Args:
            image_path: Ruta absoluta o relativa a la imagen de entrada.

        Returns:
            ``(binary_mask, annotated, original)`` para inspección inmediata.

        Raises:
            FileNotFoundError: Si la ruta no existe.
            ValueError: Si la imagen no puede decodificarse.
        """
        self.image_path = Path(image_path)

        # --- Etapa 0: Carga ---------------------------------------------------
        self.original = self._load_image(self.image_path)

        # --- Etapa 1: Preprocesamiento ----------------------------------------
        self.gray = self.to_grayscale(self.original)
        self.blurred = self.apply_gaussian_blur(self.gray)

        # --- Etapa 2: Segmentación (Otsu) -------------------------------------
        binary = self.apply_otsu_threshold(self.blurred)

        # --- Etapa 3: Morfología ----------------------------------------------
        cleaned = self.apply_morphology(binary)

        # --- Etapa 4: Contornos -----------------------------------------------
        self.annotated, self.bounding_box = self.find_largest_contour(
            self.original,
            cleaned,
        )
        self.binary_mask = cleaned

        return self.binary_mask, self.annotated, self.original

    def show_results(self, save_path: str | Path | None = None) -> Figure:
        """Muestra los tres estadios del pipeline en una sola figura.

        Args:
            save_path: Ruta opcional donde guardar la figura (ej. PNG).

        Returns:
            El objeto ``Figure`` de Matplotlib por si se quiere manipular.
        """
        if self.original.size == 0:
            raise RuntimeError(
                "No hay resultados que mostrar. Ejecuta ``run()`` primero."
            )

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        titles = [
            "Imagen Original",
            "Máscara Binaria Limpia",
            "Objeto + Rectángulo Verde",
        ]
        images = [
            cv2.cvtColor(self.original, cv2.COLOR_BGR2RGB),
            self.binary_mask,
            cv2.cvtColor(self.annotated, cv2.COLOR_BGR2RGB),
        ]
        cmaps = [None, "gray", None]

        for ax, title, img, cmap in zip(axes, titles, images, cmaps):
            ax.imshow(img, cmap=cmap)
            ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
            ax.axis("off")

        # Información adicional como ``suptitle``
        x, y, w, h = self.bounding_box
        fig.suptitle(
            f"Pipeline Clásico — {self.image_path.name}\n"
            f"Rectángulo: x={x}, y={y}, w={w}, h={h}  |  "
            f"Área ≈ {w * h} px²",
            fontsize=12,
            y=1.02,
        )
        fig.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Figura guardada en: {save_path}")

        plt.show()
        return fig

    # ==================================================================
    #     ETAPAS INDIVIDUALES — útiles para depuración
    # ==================================================================

    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Convierte una imagen BGR a escala de grises.

        Args:
            image: Imagen BGR de 3 canales.

        Returns:
            Imagen de un solo canal en escala de grises.
        """
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def apply_gaussian_blur(self, image: np.ndarray) -> np.ndarray:
        """Aplica un filtro Gaussiano para reducir ruido.

        El desenfoque Gaussiano elimina ruido de alta frecuencia y suaviza
        bordes irrelevantes antes de la segmentación.

        Args:
            image: Imagen de entrada en escala de grises (1 canal).

        Returns:
            Imagen suavizada.
        """
        return cv2.GaussianBlur(
            image,
            (self.kernel_size, self.kernel_size),
            0,
        )

    def apply_otsu_threshold(self, image: np.ndarray) -> np.ndarray:
        """Segmenta la imagen usando el método de Otsu.

        El umbral óptimo se calcula automáticamente a partir del histograma.
        Usa ``THRESH_BINARY_INV`` (objeto blanco) o ``THRESH_BINARY`` (objeto
        negro) según el atributo ``self.invert_otsu``.

        Args:
            image: Imagen en escala de grises.

        Returns:
            Máscara binaria (255 = objeto, 0 = fondo).
        """
        base_mode = (
            cv2.THRESH_BINARY_INV if self.invert_otsu else cv2.THRESH_BINARY
        )
        _, binary = cv2.threshold(
            image,
            0,      # Ignorado por Otsu
            255,    # Valor máximo
            base_mode + cv2.THRESH_OTSU,
        )
        return binary

    def apply_morphology(
        self,
        binary: np.ndarray,
        open_kernel: int | None = None,
        close_kernel: int | None = None,
    ) -> np.ndarray:
        """Limpia la máscara binaria con Apertura + Cierre.

        La **Apertura** (erosion → dilatación) elimina pequeños puntos
        blancos aislados en el fondo. El **Cierre** (dilatación → erosión)
        rellena huecos negros dentro del objeto.

        Args:
            binary: Máscara binaria (255/0).
            open_kernel: Tamaño del kernel de apertura (impar).
            close_kernel: Tamaño del kernel de cierre (impar).

        Returns:
            Máscara binaria limpia.
        """
        open_k = open_kernel or self.open_kernel
        close_k = close_kernel or self.close_kernel

        kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (open_k, open_k),
        )
        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_k, close_k),
        )

        # Apertura: elimina ruido blanco aislado en el fondo
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open)

        # Cierre: rellena huecos negros dentro del objeto
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)

        return closed

    @staticmethod
    def find_largest_contour(
        image: np.ndarray,
        binary: np.ndarray,
        color: tuple[int, int, int] | None = None,
        thickness: int | None = None,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Encuentra el contorno más grande y dibuja su rectángulo verde.

        Args:
            image: Imagen BGR original sobre la que dibujar.
            binary: Máscara binaria limpia.
            color: Color BGR del rectángulo. Por defecto ``(0, 255, 0)``.
            thickness: Grosor del rectángulo. Por defecto 2.

        Returns:
            ``(annotated_frame, (x, y, w, h))``.

        Raises:
            ValueError: Si no se encuentra ningún contorno en la máscara.
        """
        color_ = color or (0, 255, 0)
        thick = thickness or 2

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            raise ValueError(
                "No se encontraron contornos en la máscara binaria. "
                "Verifica la segmentación o la imagen de entrada."
            )

        # Seleccionar el contorno con mayor área
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)

        # Dibujar sobre una copia para no modificar el original
        annotated = image.copy()
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color_, thick)

        return annotated, (x, y, w, h)

    # ==================================================================
    #     MÉTODOS AUXILIARES
    # ==================================================================

    @staticmethod
    def _load_image(path: Path) -> np.ndarray:
        """Carga una imagen desde disco con validación.

        Args:
            path: Ruta al archivo de imagen.

        Returns:
            Imagen BGR como arreglo NumPy.

        Raises:
            FileNotFoundError: Si la ruta no existe.
            ValueError: Si OpenCV no pudo decodificar la imagen.
        """
        if not path.exists():
            raise FileNotFoundError(f"La ruta no existe: {path}")
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(
                f"No se pudo decodificar la imagen: {path}. "
                f"Verifica que sea un formato soportado (JPG, PNG, BMP, etc.)."
            )
        return img

    @staticmethod
    def _validate_kernel(value: int, name: str) -> int:
        """Valida que un kernel sea impar y positivo.

        Args:
            value: Tamaño del kernel.
            name: Nombre del parámetro para el mensaje de error.

        Returns:
            El valor validado (convertido a int si es necesario).

        Raises:
            ValueError: Si no es impar o es menor que 1.
        """
        k = int(value)
        if k < 1:
            raise ValueError(f"{name} debe ser >= 1, se recibió {value}.")
        if k % 2 == 0:
            k += 1
        return k
