"""
Script de entrada — Pipeline Clásico de Visión (Programa Delfín)

Uso:
    python main_static.py                          # Primera imagen en data/raw/
    python main_static.py --input data/raw/foo.jpg  # Imagen específica
    python main_static.py --save results/           # Guarda figura
    python main_static.py --invert-otsu False       # Objeto oscuro sobre fondo claro

Requisitos:
    - Colocar una imagen de prueba en ``data/raw/`` (JPG, PNG, BMP).
    - Tener instaladas las dependencias: opencv-python, numpy, matplotlib.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Asegurar que el directorio raíz del proyecto está en sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.processing.static_pipeline import StaticImagePipeline


def _ensure_raw_dir_exists() -> Path:
    """Crea el directorio ``data/raw/`` si no existe y retorna su ruta."""
    raw_dir = _PROJECT_ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir


def _resolve_image_path(input_arg: str | None) -> Path:
    """Determina la ruta de la imagen a procesar.

    Args:
        input_arg: Ruta proporcionada por el usuario (o ``None``).

    Returns:
        Path absoluto a la imagen.

    Raises:
        FileNotFoundError: Si no se encuentra ninguna imagen.
    """
    if input_arg:
        path = Path(input_arg).resolve()
        if not path.exists():
            raise FileNotFoundError(
                f"La ruta especificada no existe: {path}\n"
                f"Verifica el argumento --input."
            )
        return path

    # Buscar automáticamente la primera imagen en data/raw/
    raw_dir = _ensure_raw_dir_exists()
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif")
    candidates: list[Path] = []
    for ext in extensions:
        candidates.extend(sorted(raw_dir.glob(ext)))

    if not candidates:
        raise FileNotFoundError(
            f"No se encontraron imágenes en {raw_dir}/.\n"
            f"Coloca una imagen (JPG/PNG/BMP) en data/raw/ o usa --input."
        )

    return candidates[0]


def _build_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Pipeline clásico de visión por computadora — Programa Delfín",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Ejemplos:\n"
            "  python main_static.py\n"
            "  python main_static.py --input data/raw/muestra.jpg\n"
            "  python main_static.py --save results/resultado.png\n"
            "  python main_static.py --kernel-size 7 --open-kernel 5\n"
            "  python main_static.py --invert-otsu False\n"
        ),
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Ruta a la imagen de entrada. Por defecto usa la primera en data/raw/.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Ruta (archivo o directorio) donde guardar la figura de resultados.",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=StaticImagePipeline.DEFAULT_KERNEL_SIZE,
        help=f"Tamaño del kernel Gaussiano (impar, por defecto "
             f"{StaticImagePipeline.DEFAULT_KERNEL_SIZE}).",
    )
    parser.add_argument(
        "--open-kernel",
        type=int,
        default=StaticImagePipeline.DEFAULT_OPEN_KERNEL,
        help=f"Tamaño del kernel de apertura (impar, por defecto "
             f"{StaticImagePipeline.DEFAULT_OPEN_KERNEL}).",
    )
    parser.add_argument(
        "--close-kernel",
        type=int,
        default=StaticImagePipeline.DEFAULT_CLOSE_KERNEL,
        help=f"Tamaño del kernel de cierre (impar, por defecto "
             f"{StaticImagePipeline.DEFAULT_CLOSE_KERNEL}).",
    )
    parser.add_argument(
        "--invert-otsu",
        type=lambda v: v.lower() in ("true", "1", "yes"),
        default=StaticImagePipeline.DEFAULT_INVERT_OTSU,
        help=(
            "Si es True (default), el objeto segmentado aparece BLANCO sobre "
            "fondo negro (THRESH_BINARY_INV). Si es False, el objeto aparece "
            "NEGRO sobre fondo blanco (THRESH_BINARY)."
        ),
    )
    return parser


def main() -> None:
    """Punto de entrada principal."""
    parser = _build_parser()
    args = parser.parse_args()

    # 1. Resolver la imagen de entrada
    try:
        image_path = _resolve_image_path(args.input)
    except FileNotFoundError as e:
        print(f"❌ {e}", file=sys.stderr)
        sys.exit(1)

    print(f"📷 Imagen de entrada: {image_path}")

    # 2. Construir el pipeline con los parámetros del usuario
    pipeline = StaticImagePipeline(
        kernel_size=args.kernel_size,
        open_kernel=args.open_kernel,
        close_kernel=args.close_kernel,
        invert_otsu=args.invert_otsu,
    )

    # 3. Ejecutar el pipeline completo
    otsu_mode = "THRESH_BINARY_INV" if args.invert_otsu else "THRESH_BINARY"
    print("⚙️  Ejecutando pipeline...")
    print(f"   • Preprocesamiento   → Gaussiano (kernel={args.kernel_size})")
    print(f"   • Segmentación       → Otsu ({otsu_mode})")
    print(f"   • Morfología         → Apertura (kernel={args.open_kernel})"
          f" + Cierre (kernel={args.close_kernel})")
    print(f"   • Contornos          → Objeto más grande + rectángulo verde")

    try:
        binary_mask, annotated, original = pipeline.run(image_path)
    except (ValueError, FileNotFoundError) as e:
        print(f"❌ Error durante el pipeline: {e}", file=sys.stderr)
        sys.exit(1)

    x, y, w, h = pipeline.bounding_box
    print(f"✅ Pipeline completado.")
    print(f"   • Rectángulo delimitador: x={x}, y={y}, w={w}, h={h}")
    print(f"   • Área aproximada: {w * h} px²")
    print(f"   • Forma original: {original.shape[1]}×{original.shape[0]} px")

    # 4. Resolver la ruta de guardado (si aplica)
    save_path: Path | None = None
    if args.save:
        save_arg = Path(args.save)
        if save_arg.suffix:  # El usuario dio un nombre de archivo
            save_path = save_arg
        else:  # El usuario dio un directorio
            save_path = save_arg / f"resultado_{image_path.stem}.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)

    # 5. Mostrar resultados
    print("📊 Mostrando visualización con Matplotlib...")
    pipeline.show_results(save_path=save_path)

    if save_path:
        print(f"💾 Figura guardada en: {save_path.resolve()}")

    print("🎉 Procesamiento completado exitosamente.")


if __name__ == "__main__":
    main()
