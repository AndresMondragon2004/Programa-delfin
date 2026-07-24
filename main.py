import cv2
from src.processing.image_processor import VisionPipeline

def main():
    # Inicializar la captura de video usando la cámara web (index 0)
    # Intentamos primero con cv2.CAP_DSHOW para evitar problemas de MSMF en Windows
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    
    # Verificar si la cámara se abrió correctamente; si no, intentar con el backend por defecto
    if not cap.isOpened():
        print("Advertencia: No se pudo abrir la cámara con CAP_DSHOW. Intentando backend predeterminado...")
        cap = cv2.VideoCapture(0)
        
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara web (index 0) con ningún backend.")
    
    # Instanciar la clase VisionPipeline
    pipeline = VisionPipeline()
    
    try:
        print("Iniciando procesamiento de video en tiempo real. Presiona 'q' en las ventanas de OpenCV para salir.")
        # Iniciar un bucle while True para procesar el video en tiempo real
        while True:
            # Leer el frame de la cámara
            ret, frame = cap.read()
            # Si no se pudo leer el frame, romper el bucle
            if not ret:
                print("No se pudo recibir el frame de la cámara. Saliendo...")
                break
            
            # Pasar el frame original al método process_frame de VisionPipeline
            frame_con_cajas, frame_canny, bounding_boxes = pipeline.process_frame(frame)
            
            # Mostrar el frame original en una ventana
            cv2.imshow("Original Frame", frame)
            
            # Mostrar el frame procesado (Canny/bordes) en otra ventana
            cv2.imshow("Processed Frame (Edges)", frame_canny)
            
            # Mostrar la ventana de 'Detección de Objetos' usando frame_con_cajas
            cv2.imshow("Detección de Objetos", frame_con_cajas)
            
            # Si el usuario presiona la tecla 'q', romper el bucle
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Tecla 'q' presionada. Cerrando aplicación...")
                break
    finally:
        # Liberar la captura de video y destruir todas las ventanas de OpenCV
        cap.release()
        pipeline.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()